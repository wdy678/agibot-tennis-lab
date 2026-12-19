"""Export the exact A3 demo, with controller references separate from states."""
import hashlib,json,shutil,zipfile,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parents[1]
NAME='A3_135cm_upward_open_rise_aim_1_20261031'
OUT=WORKSPACE/'exports'/NAME
LEFT=['left_shoulder_pitch_joint','left_shoulder_roll_joint','left_shoulder_yaw_joint','left_elbow_joint','left_wrist_roll_joint','left_wrist_pitch_joint','left_wrist_yaw_joint']
ARMS=LEFT+[n.replace('left_','right_') for n in LEFT]
VEL=np.tile([13.613568,13.613568,15.707963,15.707963,15.707963,12.775810,12.775810],2)
EFF=np.tile([60.,60.,24.,24.,24.,6.,6.],2)

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,data):p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def csv_file(name,header,data):
    assert data.ndim==2 and len(header)==data.shape[1] and np.isfinite(data).all()
    np.savetxt(OUT/name,data,delimiter=',',fmt='%.17g',header=','.join(header),comments='',encoding='utf-8-sig')
    loaded=np.loadtxt(OUT/name,delimiter=',',skiprows=1,encoding='utf-8-sig',ndmin=2)
    assert np.array_equal(loaded,data),name

def main():
    manifest=read(ROOT/'trajectory_capture_manifest.json');archive=ROOT/'trajectory_capture.zip'
    assert archive.stat().st_size==manifest['bytes'] and sha(archive)==manifest['sha256']
    capture_dir=ROOT/'trajectory_capture';capture_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for item in z.infolist():
            target=(capture_dir/item.filename).resolve();assert capture_dir.resolve() in target.parents
        z.extractall(capture_dir)
    source=ROOT/'a3_release_up_v1';selected=read(source/'candidate_frozen.json');ident=selected['id'];assert ident=='rise_aim_1'
    raw_path=source/'episodes'/(ident+'.npz');raw=np.load(raw_path,allow_pickle=False);record=np.load(capture_dir/'capture.npz',allow_pickle=False);cap_report=read(capture_dir/'capture_validation.json')
    assert sha(raw_path)==cap_report['source_npz_sha256']
    assert all(np.array_equal(raw[k],record[k]) for k in raw.files)
    assert read(source/'replay_plan.json')['default']==ident
    model=ET.parse(source/'bimanual.xml').getroot();joint_elements=[]
    def body_joints(body):
        # MuJoCo allocates the current body's joints before its child bodies,
        # even when appended joint tags follow those bodies in the XML text.
        joint_elements.extend(el for el in body if el.tag in ['joint','freejoint'])
        for el in body:
            if el.tag=='body':body_joints(el)
    body_joints(model.find('worldbody'));adr={};qpos_names=[];start=0
    for el in joint_elements:
        n=el.get('name');adr[n]=start;size=7 if el.get('type')=='free' else 1
        qpos_names+=([n+'_x',n+'_y',n+'_z',n+'_qw',n+'_qx',n+'_qy',n+'_qz'] if size==7 else [n]);start+=size
    assert start==raw['qpos'].shape[1]==37
    limits={el.get('name'):list(map(float,el.get('range').split())) for el in joint_elements if el.get('range')}
    hand_actuators=[a for a in model.find('actuator') if a.get('name','').startswith('L_')]
    hand_names=[a.get('joint') for a in hand_actuators];all_hand=[el.get('name') for el in joint_elements if el.get('name','').startswith('L_')]
    assert len(hand_names)==10 and len(all_hand)==16
    arm_indices=[adr[n] for n in ARMS];hand_indices=[adr[n] for n in hand_names];all_hand_indices=[adr[n] for n in all_hand]
    actual=raw['qpos'][:,arm_indices];hand_actual=raw['qpos'][:,all_hand_indices];count=len(actual);time=np.arange(count)*.02;frames=np.arange(count);assert count==266
    np.testing.assert_array_equal(actual[1:,:7],raw['arm'][:,1:8]);np.testing.assert_array_equal(actual[1:,7:],raw['right'][:,1:8])
    control=record['true_control'];assert control.shape==(5300,99);np.testing.assert_allclose(control[:,0],np.arange(5300)*.001,atol=1e-10,rtol=0)
    ticks=np.arange(count-1)*20;np.testing.assert_array_equal(control[ticks,43:57],actual[:-1])
    # The terminal sample at 5.3 s has no subsequent control interval. Keep the
    # final applied reference/hand target as an explicitly documented endpoint.
    reference=np.vstack([control[ticks,1:15],control[-1,1:15]])
    hand_command=np.vstack([raw['command'],raw['command'][-1]])
    assert hand_command.shape==(266,10)
    OUT.mkdir(parents=True,exist_ok=True)
    csv_file('a3_arm14_actual_50hz.csv',['frame','time_s']+ARMS,np.column_stack([frames,time,actual]))
    csv_file('a3_arm14_reference_50hz.csv',['frame','time_s']+ARMS,np.column_stack([frames,time,reference]))
    csv_file('omnihand_left_command_10j_50hz.csv',['frame','time_s']+hand_names,np.column_stack([frames,time,hand_command]))
    csv_file('omnihand_left_actual_16j_50hz.csv',['frame','time_s']+all_hand,np.column_stack([frames,time,hand_actual]))
    prefixes=['reference_rad','reference_velocity_rad_s','reference_acceleration_rad_s2','actual_rad','actual_velocity_rad_s','applied_torque_nm','requested_torque_nm']
    control_columns=['time_s']+[f'{prefix}__{n}' for prefix in prefixes for n in ARMS]
    csv_file('arm14_control_1khz.csv',control_columns,control)
    ball_columns=['time_s','ball_x_m','ball_y_m','ball_z_m','ball_qw','ball_qx','ball_qy','ball_qz','ball_vx_m_s','ball_vy_m_s','ball_vz_m_s','ball_wx_rad_s','ball_wy_rad_s','ball_wz_rad_s','hand_ball_contact','hand_self_contact','ball_hand_penetration_m','hand_self_penetration_m','thumb_normal_force_n','index_normal_force_n','middle_normal_force_n','ring_normal_force_n','pinky_normal_force_n','palm_normal_force_n','max_tangential_force_n','ball_body_penetration_m','forbidden_ball_body_contact','left_palm_x_m','left_palm_y_m','left_palm_z_m','blade_contact','blade_normal_force_n']
    csv_file('ball_and_contacts_native.csv',ball_columns,raw['dense'])
    np.savez_compressed(OUT/'trajectory.npz',time_s_50hz=time,arm_joint_names=np.array(ARMS),arm_actual_rad_50hz=actual,arm_reference_rad_50hz=reference,hand_command_joint_names=np.array(hand_names),hand_command_rad_50hz=hand_command,hand_actual_joint_names=np.array(all_hand),hand_actual_rad_50hz=hand_actual,controller_columns=np.array(control_columns),controller_1khz=control,ball_contact_columns=np.array(ball_columns),ball_and_contacts_native=raw['dense'],qpos_column_names=np.array(qpos_names),qpos=raw['qpos'])
    shutil.copyfile(raw_path,OUT/'raw_simulation_episode.npz');shutil.copyfile(capture_dir/'capture_validation.json',OUT/'capture_validation.json');shutil.copyfile(source/'candidate_frozen.json',OUT/'simulation_metrics.json');shutil.copyfile(source/'verified_report.json',OUT/'simulation_validation_report.json')
    ref=dict(np.load(source/'references'/(selected['reference_id']+'.npz')))
    def event(t):
        f=t*50;nearest=round(f);exact=abs(f-nearest)<1e-7
        if exact:f=float(nearest)
        return dict(time_s=t,frame_float_50hz=f,exactly_on_50hz_sample=exact,sample_at_or_before=int(np.floor(f)),sample_at_or_after=int(np.ceil(f)))
    event_times=dict(right_arm_preparation_start=event(.5),right_arm_preparation_end=event(2.1),left_arm_planned_upward_start=event(float(ref['lift_start'])),palm_upward_confirmed=event(selected['release_phase']['rise_confirmed_s']),hand_open_command_start=event(selected['release_phase']['first_open_command_s']),actual_ball_release=event(selected['metrics']['release_s']),ball_apex=event(selected['metrics']['apex_s']),right_swing_start=event(selected['right_plan']['movement_start_s']),planned_blade_contact=event(selected['right_plan']['planned_hit_s']),actual_blade_contact=event(selected['hit']['time_s']))
    dump(OUT/'events.json',dict(time_origin='original simulation start t=0; not an A3 resumed-core frame',frame_indexing='zero-based, full-trajectory 50 Hz samples',events=event_times,hand_open_command_is_not_actual_ball_release=True,frame_214_is_first_open_command_not_measured_detachment=True,hardware_validated=False))
    lower=np.array([limits[n][0] for n in ARMS]);upper=np.array([limits[n][1] for n in ARMS]);reference_v=np.max(abs(control[:,15:29]),axis=0);actual_v=np.max(abs(control[:,57:71]),axis=0);torque=np.max(abs(control[:,71:85]),axis=0)
    checks=dict(source_episode_arrays_bitwise_equal=cap_report['original_episode_arrays_bitwise_equal'],csv_roundtrip_exact=True,arm_actual_matches_saved_qpos=True,control_grid_matches_saved_states=True,arm_reference_position_in_limits=bool(np.all(reference>=lower) and np.all(reference<=upper)),arm_actual_position_in_limits=bool(np.all(actual>=lower) and np.all(actual<=upper)),reference_speed_within_limits=bool(np.all(reference_v<=VEL)),actual_speed_within_limits=bool(np.all(actual_v<=VEL)),applied_arm_torque_within_limits=bool(np.all(torque<=EFF+1e-12)),hand_command_step_max_rad=float(np.max(abs(np.diff(hand_command,axis=0)))),hand_commands_inside_control_range=bool(all(np.all(hand_command[:,j]>=float(el.get('ctrlrange').split()[0])-1e-12) and np.all(hand_command[:,j]<=float(el.get('ctrlrange').split()[1])+1e-12) for j,el in enumerate(hand_actuators))))
    pre=(time>=3.9)&(time<selected['release_phase']['rise_confirmed_s']);checks['hand_command_unchanged_during_descent']=bool(np.all(hand_command[pre]==hand_command[195]));checks['first_open_command_frame_50hz']=int(np.flatnonzero((time>=3.9)&(np.max(abs(hand_command-hand_command[195]),axis=1)>1e-4))[0])
    assert all(v for k,v in checks.items() if isinstance(v,bool)),checks
    assert checks['hand_command_step_max_rad']<=.08000001 and checks['first_open_command_frame_50hz']==214
    dump(OUT/'export_validation.json',dict(checks=checks,arm_joint_names=ARMS,position_limits_rad=np.column_stack([lower,upper]).tolist(),velocity_limits_rad_s=VEL.tolist(),reference_velocity_peak_rad_s=reference_v.tolist(),actual_velocity_peak_rad_s=actual_v.tolist(),applied_torque_peak_nm=torque.tolist(),hardware_validated=False))
    metadata=dict(source_case=ident,description='A3 fixed-torso left upward-open toss and right paddle strike',sample_rate_hz=50,sample_count=266,duration_between_first_and_last_samples_s=5.3,frame_indexing='zero-based from complete simulation start',arm_joints=ARMS,hand_command_joints=hand_names,hand_actual_joints=all_hand,position_unit='rad',time_unit='s',world_axes='+X robot forward; +Y robot left; +Z upward',ball_quaternion='w,x,y,z',controller_rate_hz=1000,controller_sample_count=5300,controller_last_time_s=float(control[-1,0]),hand_update_count=265,terminal_reference_and_hand_target='5.3 s endpoint repeats the last held command; no new update was executed there',ball_trace='native variable cadence: 2 ms outside the dense interval, 0.125 ms in the dense interval; use the time_s column',source_npz_sha256=sha(raw_path),model_sha256=sha(source/'bimanual.xml'),simulation_dt_s=selected['physics_dt_s'],frozen_torso=True,rl_policy=False,reference_type='recorded nominal references of a release-event-driven planner; open-loop replay does not retain replanning',right_reference_logging='captured at the actual 1kHz controller update; original episode right[:,8:15] is a stale look-ahead diagnostic and is not used for this export',hardware_validated=False,robot_runtime_yaml_included=False)
    dump(OUT/'metadata.json',metadata)
    readme=f'''# A3 135厘米上升开手轨迹：{ident}

这是当前 a3-rise.html 默认演示对应的单次标称仿真轨迹。原始仿真与补录仿真的所有既有数组逐点一致。

建议先看 CSV；Python/MATLAB 中处理和保存精确数据用 trajectory.npz。

| 文件 | 内容 |
| --- | --- |
| a3_arm14_actual_50hz.csv | 网页中实际运动的双臂14关节角度，左7轴在前、右7轴在后 |
| a3_arm14_reference_50hz.csv | 控制器实际使用的双臂目标角度，包含在线规划后的右臂挥拍 |
| omnihand_left_command_10j_50hz.csv | 左手10个主动关节目标，与双臂共用帧号和时间 |
| omnihand_left_actual_16j_50hz.csv | 左手16个实际关节角度，包含6个机械耦合关节 |
| arm14_control_1khz.csv | 1kHz目标角、目标速度/加速度、实际角/速度、施加/请求力矩 |
| ball_and_contacts_native.csv | 球位置、姿态、速度、角速度，以及手指和球拍接触记录；保留原始非均匀时间列 |
| trajectory.npz | 带字段名、关节名和单位约定的结构化数组，可用 np.load(..., allow_pickle=False)读取 |
| raw_simulation_episode.npz | 原始仿真NPZ逐字节拷贝，SHA256记录在metadata.json中 |
| events.json | 开手、实际离手、最高点、计划触球及实际触球的原始时刻与50Hz帧对应关系 |
| export_validation.json | 导出精度、关节范围、速度、力矩、手指速率与时序检查 |
| simulation_metrics.json / simulation_validation_report.json | 当前标称结果及8组独立小扰动验证报告 |

所有关节角单位为弧度rad，时间为秒s，力矩为Nm。CSV为UTF-8 BOM，便于Windows Excel读取。

## 时间和帧号

完整记录0–5.3秒，50Hz采样共266个点、265个时间间隔。保留准备和回撤段，没有裁剪、改速、平滑或重定向。
第0帧是整个仿真的起点，不是你真机Serve中Resume后的核心帧。
手指在第214帧（4.280秒）开始张开；实际脱手为4.331625秒，落在第216与217帧之间；实际触球为4.680875秒，落在第234与235帧之间。
开手命令帧不能直接当作球实际离手帧。需要精确接触时刻时，使用events.json和原始球轨迹，而不是把事件取整到50Hz帧。
末端5.3秒样本保持最后一条目标；控制器实际更新记录为0–5.299秒共5300条。

## 使用边界

这是固定躯干的接触仿真数据。默认CSV是实际运动，reference CSV是目标指令，两者含义不同。
双臂原仿真使用限力矩反馈；手部使用独立10路关节目标；右拍在确认球离手后重新规划。
把reference CSV直接变成固定回放，会失去释放后重新规划，因此不能直接套用原来的闭环成功率。
没有生成真机运行YAML，也没有修改或部署机器人配置。若要接现有A3播放器，需要按实际控制接口转换双臂和手指，并核对开始姿势与运行时序。
关节角不是OmniHand SDK的0–4096编码；转换要使用对应型号SDK的映射，不能直接按比例替换。
该包不包含120MB的MuJoCo二进制模型。完整仿真归档另存于outputs/omnihand_rl_server_20261030/a3_release_up_v1.zip；模型SHA256为{metadata['model_sha256']}。

当前标称最高点135.58厘米、水平误差2.86毫米，8/8小扰动能触拍，三个物理步长精度检查通过。这些均是仿真结果。
'''
    (OUT/'README_中文.md').write_text(readme,encoding='utf-8')
    shutil.copyfile(Path(__file__),OUT/'export_a3_trajectory.py')
    files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}
    dump(OUT/'manifest.json',dict(source_case=ident,files=files))
    target=OUT.with_suffix('.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file():z.write(p,NAME+'/'+p.name)
    with zipfile.ZipFile(target) as z:assert z.testzip() is None
    download=ROOT/'replay_web/downloads';download.mkdir(exist_ok=True);shutil.copyfile(target,download/target.name)
    print(json.dumps(dict(folder=str(OUT),zip=str(target),bytes=target.stat().st_size,sha256=sha(target),checks=checks,download_url='http://127.0.0.1:8772/downloads/'+target.name),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
