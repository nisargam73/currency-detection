from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(rescale=1./255)
train_generator = train_datagen.flow_from_directory(
    r"C:\Users\91701\Desktop\currency detection\currency_project\dataset",
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

print("Class indices:", train_generator.class_indices)
