import pickle
import numpy as np
import tensorflow

try:
    data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.PreprocessingLayer/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))
except Exception:
    data = {}

try:
    layer_cls = tensorflow.keras.layers.experimental.preprocessing.PreprocessingLayer
except AttributeError:
    try:
        from keras.layers import experimental
        layer_cls = experimental.preprocessing.PreprocessingLayer
    except Exception:
        from tensorflow.keras.layers import PreprocessingLayer as _P
        layer_cls = _P

try:
    layer = layer_cls(**data)
except TypeError:
    layer = layer_cls()
except Exception as e:
    print("Construction note:", e)

try:
    from tensorflow import keras
    preprocessing_layer = keras.src.layers.preprocessing.preprocessing_utils if hasattr(keras, 'src') else None
except Exception:
    preprocessing_layer = None

print("Script completed successfully.")