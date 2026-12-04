import mujoco
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
TRAJ_DIR = Path(__file__).resolve().parent.parent / "data" / "trajectories"
RESULT_DIR = Path(__file__).resolve().parent.parent / "data" / "results"
from config.indy7_dimensions import TCP_OFFSET
TCP_POS = np.array([0,0,TCP_OFFSET])

import time
import mujoco.viewer

def build_model(payload: dict | None = None):
    spec = mujoco.MjSpec.from_file(str(Path(__file__).resolve().parent.parent/"model"/"indy7.urdf" ))
    spec.compiler.fusestatic = False 
    #페이로드 장착. 시각화용 메시 
    if payload is not None:
        spec.add_mesh(
            name="payload_mesh",
            file=str(Path(__file__).resolve().parent.parent / "model" / "meshes" / "payload.stl"),
            scale=[1, 1, 1],  
        )
        pay_body = spec.body("tcp").add_body(name="payload", **payload)
        pay_body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="payload_mesh",
            contype=0, mass=0.0, conaffinity=0, 
        )
    model = spec.compile()
    model.dof_damping[:] = 0
    model.dof_frictionloss[:] = 0
    model.opt.gravity[:] = [0.0, 0.0, -9.80665]
    return model

def simulate_dynamics(
    model: mujoco.MjModel,
    q: np.ndarray,
    qdot: np.ndarray,
    qddot: np.ndarray,
) -> np.ndarray:
    data = mujoco.MjData(model)
    idx = [1, 2, 4]
    N = len(q)
    torque = np.zeros((N, 3))
    contact_idx = []
    for i in range(N):
        data.qpos[idx] = q[i]
        data.qvel[idx] = qdot[i]
        data.qacc[idx] = qddot[i]
        mujoco.mj_inverse(model, data)
        if data.ncon > 0:
            contact_idx.append(i)
        torque[i] = data.qfrc_inverse[idx]
    if contact_idx:
        raise RuntimeError(f"접촉 발생: {len(contact_idx)}/{N} 샘플")
    return torque

def comvert_form(pos, mass, ipos, inertia):
    offset = pos + ipos
    cx = offset[2]
    cy = -offset[0]
    Io = inertia[1] + mass*( cx**2 + cy**2 )
    return mass, cx, cy, Io

def run_sim(traj_id: int, payload: dict | None = None):
    traj = np.load(TRAJ_DIR / f"optimized_trajectory_{traj_id:03d}.npz")
    model = build_model(payload)
    torque = simulate_dynamics(model, traj["q"], traj["qdot"], traj["qddot"])
    out_dir = RESULT_DIR / f"trajectory_{traj_id:03d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "unloaded" if payload is None else "loaded"
    out = out_dir / f"sim_{tag}.npz"
    sim_data = dict(time=traj["time"], q=traj["q"], qdot=traj["qdot"], qddot=traj["qddot"], torque=torque)
    np.savez(out, **sim_data)
    print(f"저장: {out}  |torque|_max: {np.abs(torque).max(axis=0)}")
    return torque

def view_sim(traj_id: int, payload: dict | None = None):
    traj = np.load(TRAJ_DIR / f"optimized_trajectory_{traj_id:03d}.npz")
    model = build_model(payload)
    data = mujoco.MjData(model)
    idx = [1, 2, 4]
    q = traj["q"]
    step = 40  # 4 kHz(0.00025s) × 40 = 0.01s (100 fps 실시간)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        i = 0
        while viewer.is_running():
            t0 = time.perf_counter()
            data.qpos[idx] = q[i]
            mujoco.mj_forward(model, data)
            viewer.sync()
            i = (i + step) % len(q)  # 끝나면 반복 재생
            remain = 0.01 - (time.perf_counter() - t0)
            if remain > 0:
                time.sleep(remain)

if __name__ == "__main__":
    traj_id = int(sys.argv[1])
    REAL_PAYLOAD = dict(
        pos=np.array([0.0, 0.0, 0.0]),
        mass=2.053776,
        ipos=np.array([0.000021, -0.011542, 0.145788]),
        inertia=np.array([0.005180, 0.006403, 0.001611]),
    )
    run_sim(traj_id)
    run_sim(traj_id, REAL_PAYLOAD)
    