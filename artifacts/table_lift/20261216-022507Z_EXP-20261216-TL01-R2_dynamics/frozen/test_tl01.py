"""No stepping the dynamics. All temporal fixtures are synthetic."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
from criteria import Gate, Sensors, TRIPOD
from servo import BUCKETS, Servo, XYZ, build, initial


def sample(**overrides):
    row = dict(ball=XYZ.copy(), palm=XYZ+[0,0,.12], rotation=np.eye(3),
               force=np.zeros(6), flags=np.array([True,False,False,False]),
               speed=0., feet=np.zeros((2,3)), support=np.ones(2)*280,
               penetration=0., clearance=np.ones(6)*.005, forecast=.004)
    row.update(overrides)
    return row


def holding():
    g = Gate("B")
    g.grasp,g.lift,g.off,g.n = 9999,10000,10800,18799
    g.orig = np.zeros((2,2))
    r = sample(ball=XYZ+[0,0,.15],palm=XYZ+[0,0,.27],flags=[False,True,False,False])
    r["force"][TRIPOD] = .10
    assert not g.check(18800,r)
    return g,r


def test_touch_one_step():
    g = Gate("A")
    assert g.check(0,sample(flags=[True,False,True,False]))
    assert g.reasons==["T_touch"]


def test_visual_or_prediction():
    g = Gate("B")
    assert g.check(0,sample(clearance=[.008,.008,.008,.008,.0019,.01]))
    assert g.reasons==["T_clearance"]
    g = Gate("B")
    assert g.check(0,sample(forecast=.0019))
    assert g.reasons==["T_prediction"]


def test_ejected():
    g = Gate("B")
    assert g.check(0,sample(ball=XYZ+[0,0,.01], flags=[False]*4))
    assert "G_early" in g.reasons


def test_drop():
    g,r = holding()
    r["force"][:]=0
    assert g.check(18801,r) and "H_lost" in g.reasons


def test_high_palm_low_ball():
    g = Gate("B")
    g.n,g.lift = 11599,10000
    g.orig=np.zeros((2,2))
    assert g.check(11600,sample(palm=XYZ+[0,0,.28]))
    assert "G_probe" in g.reasons


def test_slip():
    g,r = holding()
    r["palm"][0]+=.0031
    assert g.check(18801,r) and "H_slide" in g.reasons


def test_missing_record():
    g = Gate("B")
    assert g.check(1,sample()) and g.reasons==["P_record"]


def test_full_sequence():
    g = Gate("B")
    r = sample()
    for i in range(26801):
        if i==9801:
            r["force"][TRIPOD] = .10
            r["flags"][1]=True
        if i==10800:
            r["ball"][2]+=.01
            r["flags"][0]=False
        if i==18800:
            r["ball"][2]+=.14
        assert g.check(i,r)==(i==26800)
    assert g.passed and g.hold==18800 and g.lift==10000


def test_support_windows():
    g,r = holding()
    r["force"][0]=0
    for i in range(1,79):
        assert not g.check(18800+i,r)
    assert g.check(18879,r) and "H_opposition" in g.reasons
    g = Gate("A")
    r=sample(support=np.array([1.,0.]))
    for i in range(199):
        assert not g.check(i,r)
    assert g.check(199,r) and g.reasons==["W_support"]


def test_open_and_pressure():
    g = Gate("A")
    assert g.check(0,sample(flags=[True,True,False,False]))
    assert g.reasons==["W_open"]
    g = Gate("B")
    assert g.check(0,sample(penetration=.0011))
    assert g.reasons==["G_penetration"]


def test_all_initial_conditions_no_integration():
    m = build()
    sensor = Sensors(m)
    for bucket in BUCKETS:
        d = initial(m,bucket)
        r,contacts = sensor.read(d)
        assert not contacts and r["clearance"].min()>.100
        for arm in ("A","B"):
            servo = Servo(m,arm)
            ctrl=servo.control(d,0,None,r["support"],r["force"][TRIPOD])
            assert ctrl.shape==(41,) and np.isfinite(ctrl).all()
        assert d.time==0.



def test_r2_rest_sliding():
    g = Gate("A")
    g.n = 1599
    g.orig = np.zeros((2,2))
    for i in range(1600,1640):
        assert not g.check(i,sample(flags=[i%20==0,False,False,False]))
    assert g.check(1640,sample(flags=[False]*4)) and g.reasons==["W_rest"]


def test_r2_rest_instant():
    for row in (sample(speed=.0051), sample(ball=XYZ+[0,0,.000011]),
                sample(flags=[True,True,False,False])):
        g = Gate("B")
        g.n = 1599
        g.orig = np.zeros((2,2))
        assert g.check(1600,row) and "W_rest" in g.reasons
