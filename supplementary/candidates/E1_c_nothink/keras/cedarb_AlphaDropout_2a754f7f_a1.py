import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/2a754f7ffd2be066903b8e9dd7aafb2e707abf0e.p', 'rb'))
# NOTE: 'rate' argument removed; if this controlled layout semantics, downstream users must be aware of the change.
tensorflow.keras.layers.AlphaDropout(**data)
```