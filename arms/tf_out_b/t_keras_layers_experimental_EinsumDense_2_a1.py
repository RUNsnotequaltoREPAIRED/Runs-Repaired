"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.EinsumDense
tf.keras.layers.experimental.EinsumDense(equation,output_shape,activation=None,bias_axes=None,kernel_initializer='glorot_uniform',bias_initializer='zeros',kernel_regularizer=None,bias_regularizer=None,activity_regularizer=None,kernel_constraint=None,bias_constraint=None,**kwargs)
"""
tf.__version__
input_data = np.random.rand(2, 3, 4)
tf.keras.layers.EinsumDense(equation='abc,bdc->ad', output_shape=(2, 3))(input_data)