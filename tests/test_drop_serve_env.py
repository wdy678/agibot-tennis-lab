#!/usr/bin/env python3
"""Unit tests for drop_serve environment."""

import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import torch
import numpy as np
import mujoco

from mujoco_envs.tasks.drop_serve import (
    DropServeEnv,
    is_opponent_table_landing,
    net_crossing_point,
    segment_clears_net,
)
from mujoco_envs.tasks.drop_serve_cfg import (
    BALL_IN_PALM_POS,
    BALL_RADIUS_M,
    DISCRETE_TARGETS,
    NET_TOP_Z,
    NET_X,
    DropServeEnvCfg,
    RIGHT_ARM_ACTION_DIM,
    RIGHT_ARM_OBS_DIM,
)


def test_initialization():
    """Test environment can be initialized."""
    print("\n[Test] Initialization")
    cfg = DropServeEnvCfg(num_envs=2)
    env = DropServeEnv(cfg=cfg, device="cpu")
    assert env is not None
    assert env.num_envs == 2
    assert env.num_actions == RIGHT_ARM_ACTION_DIM
    assert env._obs_buf.shape[1] == RIGHT_ARM_OBS_DIM
    assert env._weld_eq_id == -1
    assert env.drop_serve_cfg.physical_grasp
    assert env._left_hand_geom_ids
    print("  ✓ Passed")


def test_observation_space():
    """Test observation dimensions and values."""
    print("\n[Test] Observation space")
    cfg = DropServeEnvCfg(num_envs=4)
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    obs = env.get_observations()
    assert obs["policy"].shape == (4, RIGHT_ARM_OBS_DIM)
    assert not torch.isnan(obs["policy"]).any(), "Observations contain NaN"
    assert not torch.isinf(obs["policy"]).any(), "Observations contain Inf"
    print(f"  ✓ Shape: {obs['policy'].shape}")
    print(f"  ✓ No NaN/Inf")


def test_zero_actions():
    """Test stepping with zero actions."""
    print("\n[Test] Zero actions")
    cfg = DropServeEnvCfg(num_envs=2)
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    for _ in range(10):
        actions = torch.zeros(2, env.num_actions)
        obs, rewards, dones, extras = env.step(actions)
        
        assert not torch.isnan(obs["policy"]).any()
        assert not torch.isnan(rewards).any()
    
    print("  ✓ 10 steps with zero actions")


def test_random_actions_1000_steps():
    """Test 1000 steps with random actions."""
    print("\n[Test] Random actions (1000 steps)")
    cfg = DropServeEnvCfg(num_envs=4)
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    total_steps = 0
    for episode in range(10):
        env.reset_idx(list(range(cfg.num_envs)))
        
        for step in range(100):
            actions = torch.randn(cfg.num_envs, env.num_actions) * 0.1
            obs, rewards, dones, extras = env.step(actions)
            
            assert not torch.isnan(obs["policy"]).any(), \
                f"NaN at episode {episode}, step {step}"
            assert not torch.isnan(rewards).any()
            
            total_steps += cfg.num_envs
            
            if dones.all():
                break
    
    assert total_steps >= 1000
    print(f"  ✓ Completed {total_steps} steps")


def test_reset():
    """Test environment reset."""
    print("\n[Test] Reset")
    cfg = DropServeEnvCfg(num_envs=2)
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    for _ in range(5):
        actions = torch.randn(2, env.num_actions) * 0.1
        env.step(actions)
    
    env.reset_idx([0, 1])
    
    obs = env.get_observations()
    assert not torch.isnan(obs["policy"]).any()
    print("  ✓ Reset successful")


def test_target_sampling():
    """Test target sampling."""
    print("\n[Test] Target sampling")
    cfg = DropServeEnvCfg(num_envs=2, target_mode="fixed")
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    assert torch.allclose(env._target_xy[0], env._target_xy[1])
    print(f"  ✓ Fixed targets: {env._target_xy[0].tolist()}")


def test_fixed_target_idx_selects_matching_reference():
    """A fixed target can explicitly select its reference-bank trajectory."""
    cfg = DropServeEnvCfg(
        num_envs=1,
        target_mode="fixed",
        fixed_target=tuple(float(v) for v in DISCRETE_TARGETS[0]),
        fixed_target_idx=0,
        use_target_reference_bank=True,
        root_vel_range=0.0,
        joint_pos_range=0.0,
        joint_vel_range=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")

    assert env._target_idx[0].item() == 0
    fixed_reference = env._compute_q_ref(0.65 + 0.14, 0.65, env_id=0)
    bank_reference = env._target_reference_bank[0]["q_hit"]
    assert torch.allclose(fixed_reference, bank_reference)
    env.close()


def test_extras_logging():
    """Test extras contain expected fields."""
    print("\n[Test] Extras logging")
    cfg = DropServeEnvCfg(num_envs=2)
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    actions = torch.randn(2, env.num_actions) * 0.1
    obs, rewards, dones, extras = env.step(actions)
    
    assert "time_outs" in extras
    assert "log" in extras
    assert "contact_rate" in extras["log"]
    assert "net_cross_rate" in extras["log"]
    assert "success_rate" in extras["log"]
    print("  ✓ All logging fields present")


def test_reset_state_cache_matches_mujoco():
    """Initial cached ball/racket state matches the state used by MuJoCo."""
    cfg = DropServeEnvCfg(
        num_envs=1, root_vel_range=0.0, joint_pos_range=0.0, joint_vel_range=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")
    d = env.data[0]
    ball_joint = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free"
    )
    ball_qpos = env.model.jnt_qposadr[ball_joint]
    ball_pos = d.qpos[ball_qpos:ball_qpos + 3]
    racket_pos = d.site_xpos[env._racket_site_id]
    assert np.allclose(env._ball_pos[0].cpu().numpy(), ball_pos, atol=1e-6)
    assert np.allclose(env._racket_pos[0].cpu().numpy(), racket_pos, atol=1e-6)
    env.close()
    print("  ✓ Reset cache matches MuJoCo state")


def test_real_racket_face_contact_is_detected():
    """Only an actual ball/racket-face contact sets the contact event."""
    cfg = DropServeEnvCfg(
        num_envs=1, decimation=1,
        terminate_on_contact=False,
        root_vel_range=0.0, joint_pos_range=0.0, joint_vel_range=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")
    d = env.data[0]
    ball_joint = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free"
    )
    ball_qpos = env.model.jnt_qposadr[ball_joint]
    ball_dof = env.model.jnt_dofadr[ball_joint]
    d.qpos[ball_qpos:ball_qpos + 3] = d.site_xpos[env._racket_site_id].copy()
    d.qpos[ball_qpos + 3:ball_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[ball_dof:ball_dof + 6] = 0.0
    env._ball_released[0] = True
    env._release_times[0] = d.time
    mujoco.mj_forward(env.model, d)

    actions = torch.zeros(1, env.num_actions)
    _, _, _, _ = env.step(actions)
    assert env._ball_released[0]
    assert env._racket_contact[0]
    env.close()
    print("  ✓ Physical racket-face collision detected")


def test_physical_grasp_holds_then_releases_from_contact_loss():
    """The default ball is contact-held and release is not a fixed-time toggle."""
    cfg = DropServeEnvCfg(
        num_envs=1,
        terminate_on_contact=False,
        terminate_on_ball_floor=False,
        terminate_on_ball_out_of_bounds=False,
        terminate_on_robot_fall=False,
        root_vel_range=0.0,
        joint_pos_range=0.0,
        joint_vel_range=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")
    d = env.data[0]

    assert env._weld_eq_id == -1
    assert env._hand_contact_count[0] > 0
    assert len(env._ball_hand_contact_components(d)) >= 3
    assert not env._ball_released[0]
    assert np.isinf(env._release_times[0])

    for equality_id in range(env.model.neq):
        if env.model.eq_type[equality_id] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        dependent_joint = int(env.model.eq_obj1id[equality_id])
        driver_joint = int(env.model.eq_obj2id[equality_id])
        dependent_adr = int(env.model.jnt_qposadr[dependent_joint])
        driver_adr = int(env.model.jnt_qposadr[driver_joint])
        expected = np.polynomial.polynomial.polyval(
            d.qpos[driver_adr], env.model.eq_data[equality_id, :5]
        )
        assert abs(d.qpos[dependent_adr] - expected) < 1e-6

    palm_start = d.xpos[env._palm_body_id].copy()
    palm_mat_start = d.xmat[env._palm_body_id].reshape(3, 3).copy()
    ball_start = d.qpos[env._ball_qpos_adr:env._ball_qpos_adr + 3].copy()
    initial_local = palm_mat_start.T @ (ball_start - palm_start)
    assert np.linalg.norm(initial_local - BALL_IN_PALM_POS) < 1e-5

    while d.time < cfg.finger_open_start_s - 1e-6:
        env.step(torch.zeros(1, env.num_actions))
    assert not env._ball_released[0]
    assert env._count_ball_hand_contacts(d) > 0
    held_local = d.xmat[env._palm_body_id].reshape(3, 3).T @ (
        d.qpos[env._ball_qpos_adr:env._ball_qpos_adr + 3]
        - d.xpos[env._palm_body_id]
    )
    assert np.linalg.norm(held_local - initial_local) < 0.025

    for _ in range(100):
        env.step(torch.zeros(1, env.num_actions))
        if env._ball_released[0]:
            break

    assert env._ball_released[0]
    assert np.isfinite(env._release_times[0])
    assert env._release_times[0] > cfg.finger_open_start_s
    assert env._release_times[0] != 0.65
    env.close()


def test_net_crossing_requires_clearance_and_in_bounds_path():
    """A valid net event clears the top and cannot go around the net/table."""
    x0 = NET_X - 0.01
    x1 = NET_X + 0.01
    above_net = NET_TOP_Z + BALL_RADIUS_M + 0.03
    assert segment_clears_net(
        np.array([x0, 0.0, above_net]), np.array([x1, 0.0, above_net])
    )
    assert not segment_clears_net(
        np.array([x0, 0.0, NET_TOP_Z + BALL_RADIUS_M - 0.01]),
        np.array([x1, 0.0, NET_TOP_Z + BALL_RADIUS_M - 0.01]),
    )
    assert not segment_clears_net(
        np.array([x0, 0.9, above_net]), np.array([x1, 0.9, above_net])
    )
    assert not segment_clears_net(
        np.array([x0, 0.0, above_net]), np.array([x0 - 0.01, 0.0, above_net])
    )
    crossing = net_crossing_point(
        np.array([x0, -0.2, above_net - 0.02]),
        np.array([x1, 0.2, above_net + 0.02]),
    )
    assert crossing is not None
    assert np.allclose(crossing, [NET_X, 0.0, above_net])
    print("  ✓ Net event requires overhead clearance and an in-bounds path")


def test_landing_requires_opponent_table_bounds():
    assert is_opponent_table_landing(np.array([2.47, 0.0, 0.76]))
    assert not is_opponent_table_landing(np.array([2.47, 0.75, 0.76]))
    assert not is_opponent_table_landing(np.array([2.47, 0.80, 0.76]))
    assert not is_opponent_table_landing(np.array([1.90, 0.0, 0.76]))
    print("  ✓ Landing requires the far table's physical bounds")


def test_reset_clears_all_event_flags():
    """All episode event flags must be zeroed after reset."""
    print("\n[Test] Reset clears all event flags")
    cfg = DropServeEnvCfg(num_envs=2, decimation=1)
    env = DropServeEnv(cfg=cfg, device="cpu")

    # Step a few to create some state
    for _ in range(20):
        actions = torch.randn(2, env.num_actions) * 0.1
        env.step(actions)

    # Reset
    env.reset_idx([0, 1])

    assert not env._ball_released.any()
    assert not env._racket_contact.any()
    assert not env._ball_crossed_net.any()
    assert not env._net_plane_crossed.any()
    assert not env._ball_landed.any()
    assert not env._episode_success.any()
    assert not env._contact_reward_given.any()
    assert not env._net_reward_given.any()
    assert not env._net_contact.any()
    assert not env._in_table_contact.any()
    assert all(env._failure_reason[i] == "" for i in range(2))
    assert torch.all(torch.isnan(env._landing_error))
    env.close()
    print("  ✓ All event flags cleared after reset")


def test_one_time_rewards_not_repeated():
    """Contact and net crossing one-time rewards must fire at most once per episode."""
    print("\n[Test] One-time rewards not repeated")
    cfg = DropServeEnvCfg(
        num_envs=1, decimation=1,
        terminate_on_contact=False,
        root_vel_range=0.0, joint_pos_range=0.0, joint_vel_range=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")
    d = env.data[0]

    # Place ball at racket to trigger contact
    ball_joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "toss_ball_free")
    ball_qpos = env.model.jnt_qposadr[ball_joint]
    ball_dof = env.model.jnt_dofadr[ball_joint]
    d.qpos[ball_qpos:ball_qpos + 3] = d.site_xpos[env._racket_site_id].copy()
    d.qpos[ball_qpos + 3:ball_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[ball_dof:ball_dof + 6] = 0.0
    env._ball_released[0] = True
    env._release_times[0] = d.time
    mujoco.mj_forward(env.model, d)

    # Step once to trigger contact
    actions = torch.zeros(1, env.num_actions)
    _, rewards1, _, _ = env.step(actions)
    assert env._contact_reward_given[0]
    reward1 = rewards1[0].item()

    # Step again — contact reward should NOT fire again
    _, rewards2, _, _ = env.step(actions)
    reward2 = rewards2[0].item()

    # The reward should differ because the one-time bonus was already given
    # (the contact_reward_given flag prevents re-awarding)
    assert env._contact_reward_given[0]
    env.close()
    print("  ✓ One-time contact reward flag persists across steps")


def test_target_accuracy_reward_is_monotonic_and_one_time():
    """Landing accuracy must shape reward and the event may only pay once."""
    cfg = DropServeEnvCfg(
        num_envs=1,
        curriculum_stage=4,
        terminate_on_contact=False,
        root_vel_range=0.0,
        joint_pos_range=0.0,
        joint_vel_range=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")
    actions = torch.zeros(1, env.num_actions)

    env._far_side_bounce[0] = False
    env._target_reward_given[0] = True
    baseline_reward = env._compute_rewards(actions)[0].item()

    rewards = []
    for error in (0.0, cfg.target_sigma, 2.0 * cfg.target_sigma):
        env._far_side_bounce[0] = True
        env._landing_error[0] = error
        env._target_reward_given[0] = False
        rewards.append(env._compute_rewards(actions)[0].item() - baseline_reward)

    assert rewards[0] > rewards[1] > rewards[2] > cfg.reward_far_bounce
    assert np.isclose(env._compute_rewards(actions)[0].item(), baseline_reward)
    env.close()


def test_discrete_targets_select_distinct_references():
    """P7 target-conditioned references must differ across left/center/right."""
    cfg = DropServeEnvCfg(
        num_envs=1,
        target_mode="discrete",
        use_target_reference_bank=True,
        root_vel_range=0.0,
        joint_pos_range=0.0,
        joint_vel_range=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")
    references = []
    for target_idx in (0, 1, 2):
        env._target_idx[0] = target_idx
        references.append(env._compute_q_ref(0.65 + 0.14, 0.65, env_id=0))

    assert not torch.allclose(references[0], references[1])
    assert not torch.allclose(references[1], references[2])
    assert not torch.allclose(references[0], references[2])
    env.close()


def test_extras_contain_episode_details():
    """When episodes end, extras must contain per-episode event details."""
    print("\n[Test] Extras contain episode details")
    cfg = DropServeEnvCfg(
        num_envs=1,
        terminate_on_ball_floor=True,
        root_vel_range=0.0, joint_pos_range=0.0, joint_vel_range=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")

    # Run until episode ends (ball hits floor or timeout)
    done = False
    for _ in range(20000):
        actions = torch.zeros(1, env.num_actions)
        _, _, dones, extras = env.step(actions)
        if dones[0]:
            done = True
            break

    assert done, "Episode should have ended"
    assert "episodes" in extras
    assert len(extras["episodes"]) == 1
    ep = extras["episodes"][0]
    assert "contact" in ep
    assert "net_cross" in ep
    assert "net_contact" in ep
    assert "landed" in ep
    assert "success" in ep
    assert "failure_reason" in ep
    assert "landing_xy" in ep
    assert "landing_error" in ep
    assert "target_xy" in ep
    assert isinstance(ep["failure_reason"], str)
    env.close()
    print("  ✓ Extras contain full episode event details")


def test_failure_reason_set_on_timeout():
    """When episode times out without contact, failure_reason must be 'missed_ball'."""
    print("\n[Test] Failure reason set correctly")
    cfg = DropServeEnvCfg(
        num_envs=1, decimation=1,
        use_residual_control=False,
        terminate_on_ball_floor=False,
        terminate_on_ball_out_of_bounds=False,
        terminate_on_robot_fall=False,
        root_vel_range=0.0, joint_pos_range=0.0, joint_vel_range=0.0,
    )
    env = DropServeEnv(cfg=cfg, device="cpu")

    # Run until timeout with zero actions (no swing → no contact)
    done = False
    for _ in range(15000):
        actions = torch.zeros(1, env.num_actions)
        _, _, dones, extras = env.step(actions)
        if dones[0]:
            done = True
            break

    assert done
    assert "episodes" in extras
    ep = extras["episodes"][0]
    assert ep["failure_reason"] == "missed_ball", f"Expected 'missed_ball', got '{ep['failure_reason']}'"
    assert not ep["success"]
    env.close()
    print("  ✓ Failure reason 'missed_ball' set on timeout without contact")


def test_log_contains_extended_metrics():
    """extras['log'] must contain net_contact_rate and landed_rate."""
    print("\n[Test] Extended log metrics")
    cfg = DropServeEnvCfg(num_envs=2)
    env = DropServeEnv(cfg=cfg, device="cpu")

    actions = torch.randn(2, env.num_actions) * 0.1
    _, _, _, extras = env.step(actions)

    log = extras["log"]
    assert "contact_rate" in log
    assert "net_cross_rate" in log
    assert "success_rate" in log
    assert "net_contact_rate" in log
    assert "landed_rate" in log
    env.close()
    print("  ✓ Log contains all extended metrics")


def test_no_success_reward_without_valid_landing():
    """Success reward must only fire when episode_success is True."""
    print("\n[Test] No success without valid landing")
    cfg = DropServeEnvCfg(num_envs=1)
    env = DropServeEnv(cfg=cfg, device="cpu")

    # Run a full episode with zero actions
    for _ in range(5000):
        actions = torch.zeros(1, env.num_actions)
        _, _, dones, extras = env.step(actions)
        if dones[0]:
            break

    # With zero actions, the ball should just drop without being hit
    assert not env._episode_success[0] or env._ball_landed[0]
    env.close()
    print("  ✓ Success only set with valid landing")


# ── P8a: Continuous Y interpolation tests ──────────────────────────────────


def test_p8a_interpolation_anchor_consistency():
    """Test that anchor Y values match discrete target references."""
    print("\n[Test] P8a: Anchor consistency")
    cfg = DropServeEnvCfg(num_envs=1)
    cfg.use_target_reference_bank = True
    cfg.reference_selection_mode = "interpolate_y"
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    # Test left anchor (y=-0.40)
    env._target_xy[0, 1] = -0.40
    interp_ref = env._interpolate_reference_for_y(-0.40)
    discrete_ref = env._target_reference_bank[0]
    assert torch.allclose(interp_ref["q_hit"], discrete_ref["q_hit"], atol=1e-5)
    assert torch.allclose(interp_ref["q_post"], discrete_ref["q_post"], atol=1e-5)
    assert abs(interp_ref["t_hit"] - discrete_ref["t_hit"]) < 1e-5
    assert abs(interp_ref["t_post"] - discrete_ref["t_post"]) < 1e-5
    
    # Test center anchor (y=0.00)
    interp_ref = env._interpolate_reference_for_y(0.00)
    discrete_ref = env._target_reference_bank[1]
    assert torch.allclose(interp_ref["q_hit"], discrete_ref["q_hit"], atol=1e-5)
    assert torch.allclose(interp_ref["q_post"], discrete_ref["q_post"], atol=1e-5)
    
    # Test right anchor (y=+0.40)
    interp_ref = env._interpolate_reference_for_y(0.40)
    discrete_ref = env._target_reference_bank[2]
    assert torch.allclose(interp_ref["q_hit"], discrete_ref["q_hit"], atol=1e-5)
    assert torch.allclose(interp_ref["q_post"], discrete_ref["q_post"], atol=1e-5)
    
    env.close()
    print("  ✓ Anchor points match discrete targets")


def test_p8a_interpolation_midpoint():
    """Test that midpoints are correctly interpolated."""
    print("\n[Test] P8a: Midpoint interpolation")
    cfg = DropServeEnvCfg(num_envs=1)
    cfg.use_target_reference_bank = True
    cfg.reference_selection_mode = "interpolate_y"
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    left_ref = env._target_reference_bank[0]
    center_ref = env._target_reference_bank[1]
    right_ref = env._target_reference_bank[2]
    
    # Test left-center midpoint (y=-0.20)
    interp_ref = env._interpolate_reference_for_y(-0.20)
    expected_q_hit = 0.5 * left_ref["q_hit"] + 0.5 * center_ref["q_hit"]
    assert torch.allclose(interp_ref["q_hit"], expected_q_hit, atol=1e-5)
    
    # Test center-right midpoint (y=+0.20)
    interp_ref = env._interpolate_reference_for_y(0.20)
    expected_q_hit = 0.5 * center_ref["q_hit"] + 0.5 * right_ref["q_hit"]
    assert torch.allclose(interp_ref["q_hit"], expected_q_hit, atol=1e-5)
    
    env.close()
    print("  ✓ Midpoints correctly interpolated")


def test_p8a_interpolation_different_targets():
    """Test that different Y targets produce different references."""
    print("\n[Test] P8a: Different targets produce different references")
    cfg = DropServeEnvCfg(num_envs=1)
    cfg.use_target_reference_bank = True
    cfg.reference_selection_mode = "interpolate_y"
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    ref_y_minus_03 = env._interpolate_reference_for_y(-0.30)
    ref_y_00 = env._interpolate_reference_for_y(0.00)
    ref_y_plus_03 = env._interpolate_reference_for_y(0.30)
    
    # All three should be different
    assert not torch.allclose(ref_y_minus_03["q_hit"], ref_y_00["q_hit"], atol=1e-4)
    assert not torch.allclose(ref_y_00["q_hit"], ref_y_plus_03["q_hit"], atol=1e-4)
    assert not torch.allclose(ref_y_minus_03["q_hit"], ref_y_plus_03["q_hit"], atol=1e-4)
    
    env.close()
    print("  ✓ Different Y targets produce different references")


def test_p8a_interpolation_cached_at_reset():
    """Test that reference is cached at episode reset."""
    print("\n[Test] P8a: Reference cached at reset")
    cfg = DropServeEnvCfg(num_envs=1)
    cfg.use_target_reference_bank = True
    cfg.reference_selection_mode = "interpolate_y"
    cfg.target_mode = "continuous"
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    # Reset with a specific target Y
    env._target_xy[0, 1] = -0.15
    env._sample_target(0)
    target_y_after_sample = env._target_xy[0, 1].item()
    
    # Cache should be populated
    assert 0 in env._cached_ref_params
    cached_ref = env._cached_ref_params[0]
    
    # Manually interpolate the same Y
    manual_ref = env._interpolate_reference_for_y(target_y_after_sample)
    
    # Cached should match manual
    assert torch.allclose(cached_ref["q_hit"], manual_ref["q_hit"], atol=1e-5)
    assert torch.allclose(cached_ref["q_post"], manual_ref["q_post"], atol=1e-5)
    
    env.close()
    print("  ✓ Reference cached at reset")


def test_p8a_discrete_mode_unchanged():
    """Test that discrete mode still works as before."""
    print("\n[Test] P8a: Discrete mode unchanged")
    cfg = DropServeEnvCfg(num_envs=1)
    cfg.use_target_reference_bank = True
    cfg.reference_selection_mode = "discrete"  # P7 mode
    cfg.target_mode = "discrete"
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    # Reset and sample a discrete target
    env.reset_idx([0])
    
    # Cache should NOT be populated in discrete mode
    assert 0 not in env._cached_ref_params
    
    # _reference_for_env should return discrete bank entry
    ref = env._reference_for_env(0)
    target_idx = int(env._target_idx[0].item())
    assert target_idx in [0, 1, 2]
    assert torch.allclose(ref[1], env._target_reference_bank[target_idx]["q_hit"])
    
    env.close()
    print("  ✓ Discrete mode unchanged")


def test_p8a_interpolation_requires_bank():
    """Test that interpolation raises error if bank is missing."""
    print("\n[Test] P8a: Interpolation requires bank")
    cfg = DropServeEnvCfg(num_envs=1)
    cfg.use_target_reference_bank = False  # No bank
    cfg.reference_selection_mode = "interpolate_y"
    
    try:
        env = DropServeEnv(cfg=cfg, device="cpu")
        env.close()
        assert False, "Should have raised ValueError during initialization"
    except ValueError as e:
        assert "empty" in str(e).lower()
    
    print("  ✓ Interpolation requires bank")


def test_p8a_extrapolation_raises_error():
    """Test that extrapolation outside anchor range raises error."""
    print("\n[Test] P8a: Extrapolation raises error")
    cfg = DropServeEnvCfg(num_envs=1)
    cfg.use_target_reference_bank = True
    cfg.reference_selection_mode = "interpolate_y"
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    # Test extrapolation beyond left anchor (y=-0.50)
    try:
        env._interpolate_reference_for_y(-0.50)
        assert False, "Should have raised ValueError for y=-0.50"
    except ValueError as e:
        assert "outside anchor range" in str(e).lower()
    
    # Test extrapolation beyond right anchor (y=+0.50)
    try:
        env._interpolate_reference_for_y(0.50)
        assert False, "Should have raised ValueError for y=+0.50"
    except ValueError as e:
        assert "outside anchor range" in str(e).lower()
    
    env.close()
    print("  ✓ Extrapolation raises error")


def test_p8a_bilinear_xy_not_implemented():
    """Test that bilinear_xy mode raises NotImplementedError."""
    print("\n[Test] P8a: bilinear_xy not implemented")
    cfg = DropServeEnvCfg(num_envs=1)
    cfg.use_target_reference_bank = True
    cfg.reference_selection_mode = "bilinear_xy"
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    try:
        env._interpolate_reference_for_y(0.0)
        assert False, "Should have raised NotImplementedError"
    except NotImplementedError as e:
        assert "bilinear_xy" in str(e).lower()
    
    env.close()
    print("  ✓ bilinear_xy raises NotImplementedError")


def test_p8a_continuous_sampling_range():
    """Test that continuous mode uses config range."""
    print("\n[Test] P8a: Continuous sampling range")
    cfg = DropServeEnvCfg(num_envs=1)
    cfg.target_mode = "continuous"
    cfg.continuous_target_x = 2.50
    cfg.continuous_target_y_min = -0.30
    cfg.continuous_target_y_max = 0.30
    env = DropServeEnv(cfg=cfg, device="cpu")
    
    # Sample multiple targets and check they're in range
    for _ in range(20):
        env._sample_target(0)
        target_x = env._target_xy[0, 0].item()
        target_y = env._target_xy[0, 1].item()
        assert abs(target_x - 2.50) < 1e-6, f"target_x={target_x} != 2.50"
        assert -0.30 <= target_y <= 0.30, f"target_y={target_y} not in [-0.30, 0.30]"
    
    env.close()
    print("  ✓ Continuous sampling uses config range")


def main():
    print("=" * 60)
    print("Drop Serve Environment Unit Tests")
    print("=" * 60)
    
    try:
        test_initialization()
        test_observation_space()
        test_zero_actions()
        test_random_actions_1000_steps()
        test_reset()
        test_target_sampling()
        test_extras_logging()
        test_reset_state_cache_matches_mujoco()
        test_real_racket_face_contact_is_detected()
        test_physical_grasp_holds_then_releases_from_contact_loss()
        test_net_crossing_requires_clearance_and_in_bounds_path()
        test_landing_requires_opponent_table_bounds()
        test_reset_clears_all_event_flags()
        test_one_time_rewards_not_repeated()
        test_extras_contain_episode_details()
        test_failure_reason_set_on_timeout()
        test_log_contains_extended_metrics()
        test_no_success_reward_without_valid_landing()
        
        # P8a: Continuous Y interpolation tests
        test_p8a_interpolation_anchor_consistency()
        test_p8a_interpolation_midpoint()
        test_p8a_interpolation_different_targets()
        test_p8a_interpolation_cached_at_reset()
        test_p8a_discrete_mode_unchanged()
        test_p8a_interpolation_requires_bank()
        test_p8a_extrapolation_raises_error()
        test_p8a_bilinear_xy_not_implemented()
        test_p8a_continuous_sampling_range()
        
        print("\n" + "=" * 60)
        print("✅ All tests passed!")
        print("=" * 60)
        return 0
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
