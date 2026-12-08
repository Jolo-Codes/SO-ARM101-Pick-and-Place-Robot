import time
import mujoco
import mujoco.viewer
import numpy as np

# Load our data from  our model
model = mujoco.MjModel.from_xml_path("SO101-Model/scene.xml")
data = mujoco.MjData(model)

#Currently learning Mujoco
mujoco.viewer.launch(model,data)