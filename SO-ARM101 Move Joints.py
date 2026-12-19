import time
import mujoco
import mujoco.viewer
import numpy as np

# Load our data from  our model
model = mujoco.MjModel.from_xml_path("SO101-Model/scene.xml")
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

print('Total number of DoFs in the model:', model.nv)
print('Generalized positions:', data.qpos)
print('Generalized velocities:', data.qvel)

with mujoco.viewer.launch_passive(model, data) as viewer:
  viewer.sync()

  while viewer.is_running():
    ...
    # Step the physics.
    mujoco.mj_step(model, data)

    data.qpos[0] += 0.01
    viewer.sync()

