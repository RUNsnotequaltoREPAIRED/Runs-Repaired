import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/d55229497f960151a60279ac566181af4f89ea60.p', 'rb'))

# Coerce array-like arguments to scalars so Keras' validation works
for key, value in list(data.items()):
    if value is not None and not np.isscalar(value):
        try:
            flat = np.ravel(np.asarray(value))
            if flat.size == 1:
                data[key] = flat[0].item() if hasattr(flat[0], 'item') else flat[0]
            elif key == 'rate':
                data[key] = float(flat[0])
        except Exception:
            pass

if 'rate' in data and data['rate'] is not None and not np.isscalar(data['rate']):
    data['rate'] = float(np.ravel(np.asarray(data['rate']))[0])

tensorflow.keras.layers.SpatialDropout1D(**data)