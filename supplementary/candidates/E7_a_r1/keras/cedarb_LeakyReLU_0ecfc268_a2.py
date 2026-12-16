```python
import os
import pickle
import numpy as np

os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import tensorflow

data = pickle.load(open('