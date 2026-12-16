import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/2e47ce811382a305516f5cf3ea6f647a3a08e014.p', 'rb'))
if 'cropping' in data:
    cropping = data['cropping']
    if isinstance(cropping, int):
        if cropping < 0:
            data['cropping'] = (0, 0)
    elif isinstance(cropping, (tuple, list)):
        data['cropping'] = tuple(max(0, v) if isinstance(v, int) else 0 for v in cropping)
tensorflow.keras.layers.Cropping1D(**data)