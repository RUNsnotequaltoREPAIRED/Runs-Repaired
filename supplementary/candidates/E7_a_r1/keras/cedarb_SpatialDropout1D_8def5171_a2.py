import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/8def51717971e4f9db84fd64c936ce79ccbf9967.p', 'rb'))

layer = tensorflow.keras.layers.SpatialDropout1D(**data)

input_shape = None
for key in ('input_shape', 'batch_input_shape', 'shape'):
    if key in data:
        input_shape = data[key]
        break

if input_shape is None:
    rate = data.get('rate', 0.5)
    input_shape = (2, 3, 4)

if isinstance(input_shape, (list, tuple)) and len(input_shape) == 2:
    input_shape = (2,) + tuple(input_shape)

inputs = tensorflow.keras.Input(shape=tuple(input_shape[1:]))
outputs = layer(inputs)
model = tensorflow.keras.Model(inputs=inputs, outputs=outputs)
model.predict(np.random.rand(*[d if d is not None else 1 for d in input_shape]).astype('float32'))
print("SpatialDropout1D layer executed successfully")