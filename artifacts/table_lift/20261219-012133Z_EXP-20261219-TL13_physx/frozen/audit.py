"""Read-only reproduction of TL00. Pass an empty directory to save a new copy.
All 54 robot coordinates are inputs. The ball remains on the table in EVERY pose.
No integration or controller, no import from a task or training package.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
import zipfile

import mujoco as mj
import numpy as np
import scipy
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CFG = ROOT / 'deploy/src/models/bin/cfg'
BODY = CFG / 'model_omnihand/a3_omnihand_body.xml'
TABLE = CFG / 'model/pingpong_table.xml'
BUNDLE = ROOT / 'a3_31dof_omnihand_left_bundle.zip'
DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')
ALIGN = ('abad', 'mcp', 'pip', 'dip')
XYZ = np.array([.66, .24, .78])
TOP = .760
BALL_RADIUS = .020
POSTURES = HERE / 'postures.json'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def model(aligned):
    tree = ET.parse(BODY)
    for node in tree.findall('./asset/mesh'):
        node.set('file', str(BODY.parent / node.get('file')))
    if aligned:
        for part in ALIGN:
            link = tree.find(f'.//body[@name="L_thumb_{part}_link"]')
            visual = link.find(f'geom[@mesh="thumb_{part}"]')
            collision = link.find(f'geom[@mesh="thumb_{part}_col"]')
            assert collision.get('quat') is None
            collision.set('quat', visual.attrib['quat'])
    tree.find('option').set('timestep', '0.00025')
    tree.getroot().append(ET.Element('include', file=str(TABLE)))
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding='unicode'))
    assert (m.nq, m.neq, m.nu) == (61, 6, 41)
    assert (m.eq_type == mj.mjtEq.mjEQ_JOINT).all()
    assert m.joint('pingpong_ball_free').qposadr[0] == 54
    assert m.geom('pingpong_ball').size[0] == BALL_RADIUS
    return m


def mesh(m, g):
    i = m.geom_dataid[g]
    assert m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH
    v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i]+m.mesh_vertnum[i]].astype(float)
    return v[ConvexHull(v).vertices]


def point_to_hull(vertices, p):
    """Exact closest point on convex mesh to an exterior point, in metres."""
    h = ConvexHull(vertices)
    n = h.equations[:, :3]
    offsets = n @ p + h.equations[:, 3]
    i = np.argmax(offsets)
    assert offsets[i] > 0
    foot = p - offsets[i] * n[i]
    if np.max(n @ foot + h.equations[:, 3]) <= 1e-11:
        return foot
    triangles = h.simplices
    a = vertices[triangles.ravel()]
    vec = vertices[triangles[:, [1, 2, 0]].ravel()] - a
    t = np.sum((p - a)*vec, axis=1) / np.sum(vec*vec, axis=1)
    candidates = a + vec * np.clip(t, 0, 1)[:, None]
    return candidates[np.argmin(np.linalg.norm(candidates-p, axis=1))]


def kinematics(m, d, q):
    d.qpos[:54] = q
    mj.mj_forward(m, d)
    assert np.array_equal(d.qpos[54:57], XYZ)


def hand_data(m):
    groups = {}
    clouds = {}
    for g, body in enumerate(m.geom_bodyid):
        name = m.body(body).name
        if not name.startswith('L_'):
            continue
        digit = name.split('_')[1]
        assert digit in DIGITS + ('palm',)
        groups.setdefault(digit, []).append(g)
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
            clouds[g] = mesh(m, g)
        else:
            assert m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE
    assert set(groups) == set(DIGITS + ('palm',))
    return groups, clouds


def height_mm(m, d, groups, clouds):
    def bottom(g):
        z = d.geom_xpos[g, 2]
        if g in clouds:
            return z + (clouds[g] @ d.geom_xmat[g].reshape(3, 3)[2]).min()
        return z - m.geom_size[g, 0]
    return {k: (min(map(bottom, gs))-TOP)*1000 for k, gs in groups.items()}


def reach_bounds(m, groups, clouds):
    # v_z <= |base translation_z| + sum_i |joint angular speed_i| * radius_i.
    # Radius upper bound from triangle inequality along the kinematic tree.
    R = np.zeros(m.nv)
    for gs in groups.values():
        for g in gs:
            r = np.linalg.norm(m.geom_pos[g])
            r += np.max(np.linalg.norm(clouds[g], axis=1)) if g in clouds else m.geom_size[g, 0]
            b = m.geom_bodyid[g]
            while b:
                for j in range(m.body_jntadr[b], m.body_jntadr[b]+m.body_jntnum[b]):
                    assert np.all(m.jnt_pos[j] == 0)
                    if j == 0:
                        R[3:6] = np.maximum(R[3:6], r)
                    else:
                        assert m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
                        R[m.jnt_dofadr[j]] = max(R[m.jnt_dofadr[j]], r)
                r += np.linalg.norm(m.body_pos[b])
                b = m.body_parentid[b]
    R[2] = 1.
    return R


def arc_bound(m, d, q0, q1, h0, h1, groups, clouds, radii):
    # Shortest quaternion arc for the root, linear joint angles. Each point is at
    # most half a subinterval away from a checked endpoint. Aim for <=0.10 mm slack.
    v = np.zeros(m.nv)
    a, b = d.qpos.copy(), d.qpos.copy()
    a[:54], b[:54] = q0, q1
    mj.mj_differentiatePos(m, v, 1., a, b)
    length = 1000 * (np.abs(v) @ radii)
    count = max(1, int(np.ceil(length / .20)))
    h = min(h0, h1)
    if h - length/2 > 7:
        count = 1
    for j in range(1, count):
        qi = a.copy()
        mj.mj_integratePos(m, qi, v, j/count)  # interpolation only
        kinematics(m, d, qi[:54])
        h = min(h, min(height_mm(m, d, groups, clouds).values()))
    return dict(subintervals=count, lower_bound_mm=h-length/(2*count)-1e-5)


def compare(m, d, groups, clouds):
    detail = {}
    for digit in ('thumb', 'index', 'ring'):
        parts = ALIGN if digit == 'thumb' else ('dip',)
        for part in parts:
            name = f'L_{digit}_{part}_link'
            b = m.body(name).id
            pair = sorted([g for g in groups[digit] if m.geom_bodyid[g] == b],
                          key=lambda g: int(m.geom_contype[g]))
            assert len(pair) == 2
            data = {}
            for k, g in zip(('visual', 'collision'), pair):
                vertices = clouds[g] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                local = (vertices-d.xpos[b]) @ d.xmat[b].reshape(3, 3)
                center = (local.min(axis=0) + local.max(axis=0)) * .5
                nearest = point_to_hull(vertices, XYZ) - XYZ
                data[k] = dict(aabb_center_link_mm=(center*1000).tolist(),
                               hull_gap_ball_mm=(np.linalg.norm(nearest)-BALL_RADIUS)*1000,
                               nearest_from_ball_mm=(nearest*1000).tolist(),
                               table_clearance_mm=1000*(vertices[:, 2].min()-TOP))
            data['center_separation_mm'] = np.linalg.norm(
                np.subtract(data['visual']['aabb_center_link_mm'], data['collision']['aabb_center_link_mm']))
            detail[name] = data
    return detail


def evaluate(postures, aligned):
    m = model(aligned)
    d = mj.MjData(m)
    d.qpos[54:57] = XYZ
    groups, clouds = hand_data(m)
    radii = reach_bounds(m, groups, clouds)
    rows, arcs = [], []
    qprev = None
    for i, entry in enumerate(postures):
        q = np.array(entry['robot_qpos'])
        assert q.shape == (54,) and np.isfinite(q).all()
        assert np.isclose(np.linalg.norm(q[3:7]), 1)
        assert i == entry['idx']
        kinematics(m, d, q)
        ranges = m.jnt_range[1:-1]
        assert ((ranges[:, 0] <= q[7:]) & (q[7:] <= ranges[:, 1])).all()
        for j in range(m.neq):
            j1, j2 = m.eq_obj1id[j], m.eq_obj2id[j]
            assert abs(q[m.jnt_qposadr[j1]]-np.polynomial.polynomial.polyval(
                q[m.jnt_qposadr[j2]], m.eq_data[j, :5])) < 1e-10
        clearance = height_mm(m, d, groups, clouds)
        contacts = [[int(c.geom1), int(c.geom2), float(1000*c.dist)] for c in d.contact]
        if i == 200:
            detail = compare(m, d, groups, clouds)
        if i == 0:
            top = m.geom('pp_top').id
            assert np.isclose(d.geom_xpos[top, 2]+m.geom_size[top, 2], TOP)
            assert np.isclose(TOP+BALL_RADIUS, XYZ[2])
        rows.append(dict(idx=i, phase=entry['phase'], clearance_mm=clearance,
                         contacts_geom_ids_dist_mm=contacts,
                         palm_xyz_m=d.body('L_palm').xpos.tolist(),
                         com_xyz_m=d.subtree_com[m.body('pelvis_link').id].tolist()))
        if qprev is not None:
            arcs.append(arc_bound(m, d, qprev, q, min(rows[-2]['clearance_mm'].values()),
                                  min(clearance.values()), groups, clouds, radii))
        qprev = q
    mins = {name: min(row['clearance_mm'][name] for row in rows) for name in groups}
    hand = {g for gs in groups.values() for g in gs}
    table = {g for g, b in enumerate(m.geom_bodyid) if m.body(b).name == 'pingpong_table'}
    flagged = [r['idx'] for r in rows if any({a, b} & hand and {a, b} & table
               for a, b, _ in r['contacts_geom_ids_dist_mm'])]
    summary = dict(geometry_counts={k: len(gs) for k, gs in groups.items()},
                   minimum_sample_mm=mins, minimum_arc_bound_mm=min(a['lower_bound_mm'] for a in arcs),
                   subintervals=sum(a['subintervals'] for a in arcs),
                   hand_table_contact_indices=flagged,
                   palm_raise_mm=1000*(rows[-1]['palm_xyz_m'][2]-rows[200]['palm_xyz_m'][2]),
                   near_ball_at_200=detail)
    return summary, dict(samples=rows, arcs=arcs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path)
    out = parser.parse_args().out
    poses = json.loads(POSTURES.read_text())
    assert [(row['phase'],row['palm_dz_mm'],row['closure']) for row in poses] == (
        [('approach',z,0) for z in range(100,-1,-1)] +
        [('closure',0,k/100) for k in range(1,101)] +
        [('raise_arm_only',z,1) for z in range(1,151)])
    results, raw = {}, {}
    for label in ['source', 'thumb_aligned']:
        results[label], raw[label] = evaluate(poses, label == 'thumb_aligned')
        print(label, results[label]['minimum_sample_mm'], results[label]['minimum_arc_bound_mm'])
    with zipfile.ZipFile(BUNDLE) as archive:
        urdf = ET.fromstring(archive.read(next(n for n in archive.namelist() if n.endswith('.urdf'))))
        dip = urdf.find('.//link[@name="L_thumb_dip_link"]')
        origins = {name: dip.find(name + '/origin').attrib for name in ('visual', 'collision')}
    paths = [BODY, TABLE, BUNDLE, POSTURES, Path(__file__).resolve()]
    paths += [BODY.parent / node.attrib['file'] for node in ET.parse(BODY).findall('./asset/mesh')]
    meta = dict(git_available=False, script='audit.py', python=sys.version, mujoco=mj.__version__,
                numpy=np.__version__, scipy=scipy.__version__, episodes=0, physics_steps=0,
                ball_static_xyz_m=XYZ.tolist(), table_z_m=TOP, sample_count=len(poses),
                urdf_thumb_dip_link=origins, sha256={str(p.relative_to(ROOT)): sha(p) for p in paths})
    if out:
        out.mkdir(parents=True, exist_ok=False)
        for name, data in [('metrics',results), ('geometry',raw), ('manifest',meta)]:
            (out / (name+'.json')).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    else:
        assert results == json.loads((HERE/'metrics.json').read_text())
        assert raw == json.loads((HERE/'geometry.json').read_text())
        assert meta == json.loads((HERE/'manifest.json').read_text())
        print('Identical on this installation. No file written.')


if __name__ == '__main__':
    main()
