"""Free-base A3 in CPU PhysX, converted from the frozen TL11 parameter arrays."""
import numpy as np
import sapien as sp
from sapien import physx as px
from scipy.spatial.transform import Rotation

from servo import STEP, audit

P = sp.Pose


def x_axis(v):
    v = np.asarray(v)
    r, _ = Rotation.align_vectors(v[None,:], np.array([[1.,0.,0.]]))
    return P(q=r.as_quat()[[3,0,1,2]])


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1))


def shape(m, g):
    kind = int(m.geom_type[g])
    size = m.geom_size[g]
    mu = float(m.geom_friction[g,0])
    mat = px.PhysxMaterial(mu,mu,0.)
    local = P(m.geom_pos[g],m.geom_quat[g])
    if kind == 7:
        # Cook in millimetres for the small hand hulls, then return to SI.
        vertices = audit.mesh(m,g)
        result = px.PhysxCollisionShapeConvexMesh(vertices*1000, np.full(3,.001,np.float32), mat)
    elif kind == 6:
        result = px.PhysxCollisionShapeBox(size,mat)
    elif kind == 2:
        result = px.PhysxCollisionShapeSphere(size[0],mat)
    elif kind in (3,5):
        cls = px.PhysxCollisionShapeCapsule if kind == 3 else px.PhysxCollisionShapeCylinder
        result = cls(size[0],size[1],mat)
        local = local * x_axis([0,0,1])
    elif kind == 4:
        xyz = np.mgrid[0:2*np.pi:24j,0:np.pi:13j].reshape(2,-1)
        a,b = xyz
        unit = np.stack([np.cos(a)*np.sin(b),np.sin(a)*np.sin(b),np.cos(b)],axis=1)
        result = px.PhysxCollisionShapeConvexMesh(unit, size.astype(np.float32), mat)
    elif kind == 0:
        result = px.PhysxCollisionShapePlane(mat)
        local = local * x_axis([0,0,1])
    else:
        raise ValueError(kind)
    result.contact_offset = .00005
    result.rest_offset = 0.
    return result, local


class PhysxPlant:
    def __init__(self,m,q):
        assert m.nbody == 68 and m.body(67).name == "pingpong_ball"
        cfg = px.get_scene_config()
        cfg.gravity = m.opt.gravity
        cfg.enable_tgs = True
        cfg.enable_enhanced_determinism = True
        px.set_scene_config(cfg)
        self.sys = px.PhysxCpuSystem()
        self.scene = sp.Scene([self.sys])
        self.scene.set_timestep(STEP)
        self.nodes = {}
        self.links = {}
        self.geometry = {}
        self.drives = {}
        self.fixed = {}
        self.m = m
        for i in range(m.nbody):
            parent = int(m.body_parentid[i])
            loc = P(m.body_pos[i], m.body_quat[i])
            if i in (0,66):
                link = px.PhysxRigidStaticComponent()
            elif i == 67:
                link = px.PhysxRigidDynamicComponent()
            elif m.body_mass[i] == 0:
                assert m.body_jntnum[i] == 0
                root, rel = self.fixed.get(parent,(parent,P()))
                self.fixed[i] = root, rel*loc
                continue
            else:
                root, rel = self.fixed.get(parent,(parent,P()))
                link = px.PhysxArticulationLinkComponent(self.links[root] if root else None)
                joint = link.joint
                if i == 1:
                    joint.type = "undefined"
                elif m.body_jntnum[i]:
                    j = int(m.body_jntadr[i])
                    assert m.body_jntnum[i] == 1 and np.all(m.jnt_pos[j] == 0)
                    joint.type = "revolute"
                    joint.name = m.joint(j).name
                    frame = x_axis(m.jnt_axis[j])
                    joint.pose_in_parent = rel * loc * frame
                    joint.pose_in_child = frame
                    joint.limit = m.jnt_range[j]
                    joint.set_armature([m.dof_armature[m.jnt_dofadr[j]]])
                    self.drives[j] = joint
                else:
                    joint.type = "fixed"
                    joint.pose_in_parent = rel * loc
            link.name = m.body(i).name
            node = sp.Entity()
            node.name = link.name
            node.add_component(link)
            self.nodes[i], self.links[i] = node, link
        for g, body in enumerate(m.geom_bodyid):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            geom, loc = shape(m,g)
            i,rel = self.fixed.get(body,(body,P()))
            geom.local_pose = rel*loc
            geom.set_collision_groups([1,6,0,0] if 1<=i<=65 else
                                      ([2,5,0,0] if i==67 else [4,3,0,0]))
            self.links[i].attach(geom)
            self.geometry[geom] = g
        for i,link in self.links.items():
            if i in (0,66):
                self.nodes[i].pose = P(m.body_pos[i],m.body_quat[i])
                continue
            link.mass = m.body_mass[i]
            link.cmass_local_pose = P(m.body_ipos[i],m.body_iquat[i])
            link.inertia = m.body_inertia[i]
            link.linear_damping = 0
            link.angular_damping = 0
        self.ball = self.links[67]
        self.nodes[67].pose = P(q[54:57],q[57:61])
        self.nodes[1].pose = P(q[:3],q[3:7])
        self.robot = self.links[1].articulation
        for slave, master, c in zip(m.eq_obj1id,m.eq_obj2id,m.eq_data):
            child = self.drives[slave]
            ref = self.drives[master]
            ratio = c[1]
            if child.parent_link != ref.child_link:
                # Thumb DIP is specified relative to MCP, with PIP in between.
                assert m.joint(int(slave)).name == "L_thumb_dip_joint"
                ref = self.drives[m.eq_obj1id[0]]
                ratio /= m.eq_data[0,1]
            assert child.parent_link == ref.child_link
            self.robot.create_fixed_tendon([ref.parent_link,ref.child_link,child.child_link],
                  [0,-ratio,1],[0,-1/ratio,1],stiffness=1e5,damping=1.)
        for entity in self.nodes.values():
            self.scene.add_entity(entity)
        for body in (self.robot,self.ball):
            body.solver_position_iterations = 32
            body.solver_velocity_iterations = 8
        self.order = np.array([m.joint(j.name).id-1 for j in self.robot.active_joints])
        assert sorted(self.order) == list(range(47))
        self.rev = np.argsort(self.order)
        self.robot.qpos = q[7:54][self.order]
        self.robot.qvel = np.zeros(47)
        self.joints = [self.drives[j] for j in m.actuator_trnid[:,0]]
        for i,joint in enumerate(self.joints):
            j = m.actuator_trnid[i,0]
            joint.set_drive_property(m.actuator_gainprm[i,0],-m.actuator_biasprm[i,2],
                                     m.jnt_actfrcrange[j,1], "force")

    def set_command(self,cmd):
        for joint, value in zip(self.joints, cmd):
            joint.set_drive_target(float(value))

    def state(self):
        r = self.robot
        root = r.root_pose
        rot = rotation(root.q)
        omega = r.root_angular_velocity
        linear = r.root_linear_velocity - np.cross(omega,rot.apply(self.m.body_ipos[1]))
        ball = self.ball.entity_pose
        q = np.concatenate([root.p,root.q,r.qpos[self.rev],ball.p,ball.q]).astype(float)
        v = np.concatenate([linear,rot.inv().apply(omega),r.qvel[self.rev],
                            self.ball.linear_velocity,rotation(ball.q).inv().apply(self.ball.angular_velocity)])
        q[3:7] /= np.linalg.norm(q[3:7])
        q[57:] /= np.linalg.norm(q[57:])
        return q,v

    def contacts(self):
        for c in self.sys.get_contacts():
            a,b = [self.geometry[s] for s in c.shapes]
            for point in c.points:
                normal = point.normal
                force = abs(np.dot(point.impulse,normal))/STEP
                if force > 0:
                    yield a,b,point.separation,*point.position,*normal,float(force),*point.impulse

    def check(self,d):
        distances,angles = [],[]
        for i,link in self.links.items():
            if i==0:
                continue
            pose = link.entity_pose
            distances.append(np.linalg.norm(pose.p - d.xpos[i]))
            angles.append((rotation(d.xquat[i]).inv()*rotation(pose.q)).magnitude())
            if i!=66:
                np.testing.assert_allclose(link.mass,self.m.body_mass[i],rtol=1e-5)
                np.testing.assert_allclose(link.inertia,self.m.body_inertia[i],rtol=1e-5)
        err = dict(position_m=max(distances),angle_rad=max(angles),shapes=len(self.geometry))
        assert err["position_m"] <= .00005 and err["angle_rad"] <= .0001, err
        np.testing.assert_allclose(self.state()[0],d.qpos,atol=2e-7)
        for j, joint in self.drives.items():
            np.testing.assert_allclose(joint.armature,[self.m.dof_armature[self.m.jnt_dofadr[j]]],rtol=1e-5)
        return err
