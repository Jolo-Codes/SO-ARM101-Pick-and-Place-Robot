import time
import mujoco
import mujoco.viewer
import numpy as np

#Load our data from  our model
model = mujoco.MjModel.from_xml_path("SO101-Model/scene.xml")
data = mujoco.MjData(model)

#Launches the simulator
mujoco.viewer.launch(model, data)

for i in range(data.ncon):
    contact = data.contact[i]

    print(
        "Collision:",
        model.geom(contact.geom1).name,
        model.geom(contact.geom2).name
    )

