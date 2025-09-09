

from roboflow import Roboflow
rf = Roboflow(api_key="WvutaRQC3rtGRJbKdIra")
project = rf.workspace("ppekit-ykgic").project("construction-site-safety-nveyz")
version = project.version(3)
dataset = version.download("yolov11")
                