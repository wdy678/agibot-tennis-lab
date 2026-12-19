from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
pytest.importorskip("rclpy")
import sensor_screen as sc


def test_cdr_compare_preserves_payload_and_ignores_only_padding():
    import base64
    import copy
    from screen_evidence import same_messages
    pair = sc.synthetic(np.array([.66,.24,.78]),np.array([0.,0.,1.,1.,0.,0.,0.]))
    changed = copy.deepcopy(pair)
    raw = bytearray(base64.b64decode(changed[0]["m"]["cdr_base64"]))
    raw[23] ^= 1
    changed[0]["m"]["cdr_base64"] = base64.b64encode(raw).decode()
    assert same_messages(pair,changed)
    raw[28] ^= 1
    changed[0]["m"]["cdr_base64"] = base64.b64encode(raw).decode()
    assert not same_messages(pair,changed)
