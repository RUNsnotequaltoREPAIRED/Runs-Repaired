import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/1d7017b5641a75c0ea45c8231a570fc5400a88a3.p', 'rb'))
data = {k: (v.item() if isinstance(v, np.generic) else (float(v[0]) if isinstance(v, np.ndarray) and v.ndim == 1 else float(v) if isinstance(v, np.ndarray) else v)) for k, v in data.items()}
tensorflow.keras.layers.SpatialDropout2D(**data)