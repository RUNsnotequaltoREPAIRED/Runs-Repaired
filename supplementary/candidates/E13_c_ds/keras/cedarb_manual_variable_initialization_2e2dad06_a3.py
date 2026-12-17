```python
import pickle
import numpy as np
import tensorflow
import tensorflow.keras.backend as _kb

# Compatibility shim: this backend no longer exposes manual_variable_initialization,
# so provide the