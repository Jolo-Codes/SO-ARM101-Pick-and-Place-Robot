import time
import mujoco
import mujoco.viewer
import numpy as np

# Load our data from  our model
model = mujoco.MjModel.from_xml_path("SO101-Model/scene.xml")
data = mujoco.MjData(model)

body_names = [model.body(i).name for i in range(model.nbody)]
site_names = [model.site(j).name for j in range(model.nsite)]
joint_names = [model.joint(k).name for k in range(model.njnt)]

print(model.site(1).name)


mujoco.viewer.launch(model, data)

with mujoco.viewer.launch_passive(model,data) as viewer:
    mujoco.mj_step(model, data)
    viewer.sync()

    for i in range(len(body_names)):
        print(f"{body_names[i]} is at {data.xpos[i]}")

    for j in range(len(site_names)):
        print(f"{site_names[j]} is at {data.site_xpos[j]}")

    for i in range(len(data.ctrl)):
        print(data.ctrl[i])

    print(data.site_xpos[1])
    print(tuple(data.site_xpos[1]))

    print("\n post rotation")
    data.ctrl[1] = -0.4
    data.ctrl[2] = -0.2
    for i in range(1000):
        mujoco.mj_step(model, data)
    viewer.sync()

    for i in range(len(body_names)):
        print(f"{body_names[i]} is at {data.xpos[i]}")

    for j in range(len(site_names)):
        print(f"{site_names[j]} is at {data.site_xpos[j]}")

    while viewer.is_running():
        pass

