import os
from roboflow import Roboflow

r = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
p = r.workspace("rizwan-saeed-o3zva").project("lays-detection-klhie")
v = max(p.versions(), key=lambda x: int(str(x.version).split("/")[-1]))
v.download("yolov8", location="data/lays")
