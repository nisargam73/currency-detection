import os

data_dir = r"C:\Users\91701\Desktop\currency detection\currency_project\dataset"
classes = os.listdir(data_dir)

for cls in classes:
    class_path = os.path.join(data_dir, cls)
    if os.path.isdir(class_path):
        num_images = len(os.listdir(class_path))
        print(f"{cls}: {num_images} images")
