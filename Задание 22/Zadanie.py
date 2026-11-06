import tensorflow_datasets as tfds
ds_train_tf, ds_validation_tf, ds_test_tf = tfds.load(
    name='titanic',
    split=['train[:70%]', 'train[70%:80%]', 'train[80%:90%]'],
    as_supervised=True
)
for x, y in ds_train_tf.take(1):
    print(f"x={x}")
    print(f"y={y}")