import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/1e3ef7338dba8022cc828c18c2cf042ba3b94ddd.p', 'rb'))
data = {k: (v.item() if isinstance(v, np.generic) else (v if not isinstance(v, np.ndarray) else v.item())) for k, v in data.items()}
tensorflow.keras.layers.SpatialDropout1D(**data)