import time
import mujoco
import mujoco.viewer
import numpy as np

#Load our data from  our model
model = mujoco.MjModel.from_xml_path("SO101-Model/scene.xml")
data = mujoco.MjData(model)

#Launches the simulator
#mujoco.viewer.launch(model, data)

body_names = [model.body(i).name for i in range (model.nbody)]
joint_names = [model.joint(j).name for j in range (model.njnt)]

print(f"The body names are {body_names}")
print(f"The joint names are {joint_names}")

print("")

mujoco.mj_step(model,data)

for i in range(len(body_names)):
    print(f"The body: {body_names[i]} is at {data.xpos[i]}")


print("")

for j in range(len(joint_names)):
        print(f"The joint: {joint_names[j]} is at {data.xanchor[j]}")