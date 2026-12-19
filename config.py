# Settings shared by every part of the project

MODEL_NAME = "cpu_model"        # name of the model in the MLflow registry
PROD_ALIAS = "production"       # label that marks the live version

# Trusted exam: real readings kept aside, never used for training
EXAM_TRAFFIC = [[420], [480], [530], [580], [630]]
EXAM_CPU     = [65, 74, 82, 89, 97]

GATE_TOLERANCE  = 1     # new model may miss by at most 1 more than the live one
SCALE_UP_AT_CPU = 80    # autoscaler adds a server above this predicted CPU %
