import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk, ImageDraw
import numpy as np
import os
from datetime import datetime


class Perceptron:
    
    def __init__(self, input_size, num_classes=2):
        self.input_size = input_size
        self.num_classes = num_classes
        self.weights = np.random.uniform(-0.5, 0.5, (num_classes, input_size))
        self.biases = np.random.uniform(-0.5, 0.5, num_classes)
        self.training_log = []
        
    def activation(self, x):
        return 1 if x >= 0 else 0
    
    def activation_raw(self, x):
        return x
    
    def predict(self, inputs):
        inputs = np.array(inputs).flatten()
        raw_outputs = []
        activated_outputs = []
        
        for i in range(self.num_classes):
            raw = np.dot(self.weights[i], inputs) + self.biases[i]
            raw_outputs.append(raw)
            activated_outputs.append(self.activation(raw))
        
        predicted_class = np.argmax(raw_outputs)
        
        return predicted_class, raw_outputs, activated_outputs
    
    def train_step(self, inputs, target_class, learning_rate):
        inputs = np.array(inputs).flatten()
        
        target = np.zeros(self.num_classes)
        target[target_class] = 1
        
        total_error = 0
        
        for i in range(self.num_classes):
            raw = np.dot(self.weights[i], inputs) + self.biases[i]
            output = self.activation(raw)
            
            error = target[i] - output
            total_error += abs(error)
            
            self.weights[i] += learning_rate * error * inputs
            self.biases[i] += learning_rate * error
        
        return total_error
    
    def train(self, training_data, labels, learning_rate=0.1, max_epochs=1000, 
              target_error=0.0, callback=None):
        self.training_log = []
        
        for epoch in range(max_epochs):
            total_epoch_error = 0
            
            for inputs, label in zip(training_data, labels):
                error = self.train_step(inputs, label, learning_rate)
                total_epoch_error += error
            
            avg_error = total_epoch_error / len(training_data)
            
            log_entry = {
                'epoch': epoch + 1,
                'error': avg_error,
                'weights': self.weights.copy(),
                'biases': self.biases.copy()
            }
            self.training_log.append(log_entry)
            
            if callback:
                callback(log_entry)
            
            if avg_error <= target_error:
                break
        
        return self.training_log
    
    def get_weights_str(self):
        result = ""
        for i in range(self.num_classes):
            result += f"Нейрон {i} (класс {i}):\n"
            result += f"  Веса: {np.round(self.weights[i], 4).tolist()}\n"
            result += f"  Порог: {round(self.biases[i], 4)}\n"
        return result


class PerceptronApp:
    
    def __init__(self, root):
        self.root = root
        self.root.title("Распознавание изображений персептроном")
        self.root.geometry("1400x900")
        
        self.images = []
        self.perceptron = None
        self.image_size = (8, 8)
        self.class_names = ["Класс 0", "Класс 1"]
        
        style = ttk.Style()
        style.configure('Title.TLabel', font=('Helvetica', 14, 'bold'))
        style.configure('Header.TLabel', font=('Helvetica', 11, 'bold'))
        
        self.create_widgets()
        
    def create_widgets(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.settings_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.settings_frame, text="Настройки и данные")
        
        self.training_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.training_frame, text="Обучение")
        
        self.recognition_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.recognition_frame, text="Распознавание")
        
        self.create_settings_tab()
        self.create_training_tab()
        self.create_recognition_tab()
        
    def create_settings_tab(self):
        left_frame = ttk.LabelFrame(self.settings_frame, text="Параметры", padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        
        ttk.Label(left_frame, text="Размер изображения:", style='Header.TLabel').pack(anchor=tk.W)
        
        size_frame = ttk.Frame(left_frame)
        size_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(size_frame, text="Ширина:").pack(side=tk.LEFT)
        self.width_var = tk.StringVar(value="8")
        ttk.Entry(size_frame, textvariable=self.width_var, width=5).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(size_frame, text="Высота:").pack(side=tk.LEFT)
        self.height_var = tk.StringVar(value="8")
        ttk.Entry(size_frame, textvariable=self.height_var, width=5).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(left_frame, text="Количество классов:", style='Header.TLabel').pack(anchor=tk.W, pady=(10,0))
        self.num_classes_var = tk.StringVar(value="2")
        class_frame = ttk.Frame(left_frame)
        class_frame.pack(fill=tk.X, pady=5)
        ttk.Entry(class_frame, textvariable=self.num_classes_var, width=5).pack(side=tk.LEFT)
        ttk.Button(class_frame, text="Применить", command=self.update_classes).pack(side=tk.LEFT, padx=10)
        
        ttk.Label(left_frame, text="Названия классов:", style='Header.TLabel').pack(anchor=tk.W, pady=(10,0))
        self.class_names_frame = ttk.Frame(left_frame)
        self.class_names_frame.pack(fill=tk.X, pady=5)
        self.class_entries = []
        self.update_class_entries()
        
        ttk.Separator(left_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)
        ttk.Label(left_frame, text="Параметры обучения:", style='Header.TLabel').pack(anchor=tk.W)
        
        ttk.Label(left_frame, text="Коэффициент обучения:").pack(anchor=tk.W, pady=(5,0))
        self.lr_var = tk.StringVar(value="0.1")
        ttk.Entry(left_frame, textvariable=self.lr_var, width=10).pack(anchor=tk.W)
        
        ttk.Label(left_frame, text="Макс. эпох:").pack(anchor=tk.W, pady=(5,0))
        self.epochs_var = tk.StringVar(value="100")
        ttk.Entry(left_frame, textvariable=self.epochs_var, width=10).pack(anchor=tk.W)
        
        ttk.Label(left_frame, text="Целевая ошибка:").pack(anchor=tk.W, pady=(5,0))
        self.target_error_var = tk.StringVar(value="0.0")
        ttk.Entry(left_frame, textvariable=self.target_error_var, width=10).pack(anchor=tk.W)
        
        ttk.Separator(left_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)
        ttk.Button(left_frame, text="Загрузить изображения", 
                   command=self.load_images).pack(fill=tk.X, pady=5)
        ttk.Button(left_frame, text="Очистить выборку", 
                   command=self.clear_images).pack(fill=tk.X, pady=5)
        
        right_frame = ttk.LabelFrame(self.settings_frame, text="Обучающая выборка", padding=10)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.images_canvas = tk.Canvas(right_frame, bg='#2b2b2b')
        scrollbar = ttk.Scrollbar(right_frame, orient=tk.VERTICAL, command=self.images_canvas.yview)
        self.scrollable_frame = ttk.Frame(self.images_canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.images_canvas.configure(scrollregion=self.images_canvas.bbox("all"))
        )
        
        self.images_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.images_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.images_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.sample_info = ttk.Label(right_frame, text="Загружено изображений: 0")
        self.sample_info.pack(side=tk.BOTTOM, pady=5)
        
    def create_training_tab(self):
        top_frame = ttk.Frame(self.training_frame)
        top_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Button(top_frame, text="Начать обучение", 
                   command=self.start_training).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="Сбросить веса", 
                   command=self.reset_weights).pack(side=tk.LEFT, padx=5)
        
        main_frame = ttk.Frame(self.training_frame)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        weights_frame = ttk.LabelFrame(main_frame, text="Веса и пороги", padding=10)
        weights_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.weights_text = scrolledtext.ScrolledText(weights_frame, width=40, height=20, 
                                                       font=('Courier', 10))
        self.weights_text.pack(fill=tk.BOTH, expand=True)
        
        log_frame = ttk.LabelFrame(main_frame, text="Протокол обучения", padding=10)
        log_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.log_text = scrolledtext.ScrolledText(log_frame, width=60, height=20,
                                                   font=('Courier', 10))
        self.log_text.pack(fill=tk.BOTH, expand=True)
        
        progress_frame = ttk.Frame(self.training_frame)
        progress_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.progress_label = ttk.Label(progress_frame, text="Готов к обучению")
        self.progress_label.pack(side=tk.LEFT)
        
        self.progress_bar = ttk.Progressbar(progress_frame, length=400, mode='determinate')
        self.progress_bar.pack(side=tk.LEFT, padx=10)
        
    def create_recognition_tab(self):
        top_frame = ttk.Frame(self.recognition_frame)
        top_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Button(top_frame, text="Загрузить изображение для распознавания", 
                   command=self.load_recognition_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="Распознать", 
                   command=self.recognize).pack(side=tk.LEFT, padx=5)
        
        main_frame = ttk.Frame(self.recognition_frame)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        image_frame = ttk.LabelFrame(main_frame, text="Распознаваемое изображение", padding=10)
        image_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=5)
        
        self.recognition_canvas = tk.Canvas(image_frame, width=200, height=200, bg='#2b2b2b')
        self.recognition_canvas.pack(pady=10)
        
        ttk.Label(image_frame, text="Или выберите из выборки:").pack(pady=5)
        self.sample_listbox = tk.Listbox(image_frame, height=10, width=30)
        self.sample_listbox.pack(pady=5)
        self.sample_listbox.bind('<<ListboxSelect>>', self.on_sample_select)
        
        result_frame = ttk.LabelFrame(main_frame, text="Результат распознавания", padding=10)
        result_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.result_label = ttk.Label(result_frame, text="—", font=('Helvetica', 24, 'bold'))
        self.result_label.pack(pady=20)
        
        ttk.Separator(result_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)
        
        self.recognition_details = scrolledtext.ScrolledText(result_frame, width=50, height=20,
                                                              font=('Courier', 10))
        self.recognition_details.pack(fill=tk.BOTH, expand=True)
        
        weights_frame = ttk.LabelFrame(main_frame, text="Веса нейронов", padding=10)
        weights_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=5)
        
        self.recognition_weights_text = scrolledtext.ScrolledText(weights_frame, width=35, height=25,
                                                                   font=('Courier', 10))
        self.recognition_weights_text.pack(fill=tk.BOTH, expand=True)
        
        self.current_recognition_image = None
        
    def update_class_entries(self):
        for widget in self.class_names_frame.winfo_children():
            widget.destroy()
        
        self.class_entries = []
        num_classes = int(self.num_classes_var.get())
        
        for i in range(num_classes):
            frame = ttk.Frame(self.class_names_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=f"Класс {i}:").pack(side=tk.LEFT)
            var = tk.StringVar(value=f"Класс {i}")
            entry = ttk.Entry(frame, textvariable=var, width=15)
            entry.pack(side=tk.LEFT, padx=5)
            self.class_entries.append(var)
            
    def update_classes(self):
        try:
            num_classes = int(self.num_classes_var.get())
            if num_classes < 2:
                messagebox.showerror("Ошибка", "Минимум 2 класса")
                return
            self.class_names = [f"Класс {i}" for i in range(num_classes)]
            self.update_class_entries()
        except ValueError:
            messagebox.showerror("Ошибка", "Введите корректное число классов")
            
    def load_images(self):
        files = filedialog.askopenfilenames(
            title="Выберите изображения",
            filetypes=[
                ("Изображения", "*.png *.jpg *.jpeg *.bmp *.gif"),
                ("Все файлы", "*.*")
            ]
        )
        
        if not files:
            return
            
        try:
            width = int(self.width_var.get())
            height = int(self.height_var.get())
            self.image_size = (width, height)
        except ValueError:
            messagebox.showerror("Ошибка", "Неверный размер изображения")
            return
        
        num_classes = int(self.num_classes_var.get())
        
        for file_path in files:
            img = Image.open(file_path)
            img = img.convert('L')
            img = img.resize(self.image_size, Image.Resampling.LANCZOS)
            
            img_array = np.array(img)
            img_binary = (img_array > 127).astype(float)
            
            class_dialog = tk.Toplevel(self.root)
            class_dialog.title("Выбор класса")
            class_dialog.geometry("300x150")
            class_dialog.transient(self.root)
            class_dialog.grab_set()
            
            ttk.Label(class_dialog, text=f"Файл: {os.path.basename(file_path)}").pack(pady=10)
            ttk.Label(class_dialog, text="Выберите класс:").pack()
            
            class_var = tk.IntVar(value=0)
            for i in range(num_classes):
                name = self.class_entries[i].get() if i < len(self.class_entries) else f"Класс {i}"
                ttk.Radiobutton(class_dialog, text=name, variable=class_var, value=i).pack()
            
            result = [None]
            
            def confirm():
                result[0] = class_var.get()
                class_dialog.destroy()
                
            ttk.Button(class_dialog, text="OK", command=confirm).pack(pady=10)
            
            self.root.wait_window(class_dialog)
            
            if result[0] is not None:
                self.images.append({
                    'path': file_path,
                    'image': img,
                    'array': img_binary,
                    'label': result[0]
                })
        
        self.update_images_display()
        self.update_sample_listbox()
        
    def update_images_display(self):
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        num_cols = 5
        for i, img_data in enumerate(self.images):
            row = i // num_cols
            col = i % num_cols
            
            frame = ttk.Frame(self.scrollable_frame, padding=5)
            frame.grid(row=row, column=col, padx=5, pady=5)
            
            display_img = img_data['image'].resize((64, 64), Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(display_img)
            
            label = ttk.Label(frame, image=photo)
            label.image = photo
            label.pack()
            
            class_name = self.class_entries[img_data['label']].get() if img_data['label'] < len(self.class_entries) else f"Класс {img_data['label']}"
            ttk.Label(frame, text=class_name).pack()
            
            del_btn = ttk.Button(frame, text="X", width=3, 
                                command=lambda idx=i: self.remove_image(idx))
            del_btn.pack()
        
        self.sample_info.config(text=f"Загружено изображений: {len(self.images)}")
        
    def update_sample_listbox(self):
        self.sample_listbox.delete(0, tk.END)
        for i, img_data in enumerate(self.images):
            class_name = self.class_entries[img_data['label']].get() if img_data['label'] < len(self.class_entries) else f"Класс {img_data['label']}"
            self.sample_listbox.insert(tk.END, f"{os.path.basename(img_data['path'])} [{class_name}]")
            
    def remove_image(self, idx):
        if 0 <= idx < len(self.images):
            del self.images[idx]
            self.update_images_display()
            self.update_sample_listbox()
            
    def clear_images(self):
        self.images = []
        self.update_images_display()
        self.update_sample_listbox()
        
    def start_training(self):
        if len(self.images) < 2:
            messagebox.showerror("Ошибка", "Загрузите минимум 2 изображения")
            return
        
        try:
            learning_rate = float(self.lr_var.get())
            max_epochs = int(self.epochs_var.get())
            target_error = float(self.target_error_var.get())
            num_classes = int(self.num_classes_var.get())
        except ValueError:
            messagebox.showerror("Ошибка", "Проверьте параметры обучения")
            return
        
        training_data = [img['array'].flatten() for img in self.images]
        labels = [img['label'] for img in self.images]
        
        input_size = self.image_size[0] * self.image_size[1]
        
        self.perceptron = Perceptron(input_size, num_classes)
        
        self.log_text.delete(1.0, tk.END)
        self.weights_text.delete(1.0, tk.END)
        
        self.log_text.insert(tk.END, f"=== Начало обучения ===\n")
        self.log_text.insert(tk.END, f"Время: {datetime.now().strftime('%H:%M:%S')}\n")
        self.log_text.insert(tk.END, f"Размер изображения: {self.image_size}\n")
        self.log_text.insert(tk.END, f"Количество входов: {input_size}\n")
        self.log_text.insert(tk.END, f"Количество классов: {num_classes}\n")
        self.log_text.insert(tk.END, f"Коэффициент обучения: {learning_rate}\n")
        self.log_text.insert(tk.END, f"Макс. эпох: {max_epochs}\n")
        self.log_text.insert(tk.END, f"Целевая ошибка: {target_error}\n")
        self.log_text.insert(tk.END, f"Количество образцов: {len(training_data)}\n")
        self.log_text.insert(tk.END, "=" * 40 + "\n\n")
        
        self.progress_bar['maximum'] = max_epochs
        self.progress_bar['value'] = 0
        
        def training_callback(log_entry):
            self.progress_bar['value'] = log_entry['epoch']
            self.progress_label.config(
                text=f"Эпоха {log_entry['epoch']}, ошибка: {log_entry['error']:.4f}"
            )
            
            if log_entry['epoch'] <= 10 or log_entry['epoch'] % 10 == 0 or log_entry['error'] <= target_error:
                self.log_text.insert(tk.END, f"Эпоха {log_entry['epoch']:4d}: ошибка = {log_entry['error']:.6f}\n")
                self.log_text.see(tk.END)
            
            self.root.update()
        
        log = self.perceptron.train(training_data, labels, learning_rate, 
                                     max_epochs, target_error, training_callback)
        
        self.weights_text.insert(tk.END, "=== Итоговые веса ===\n\n")
        self.weights_text.insert(tk.END, self.perceptron.get_weights_str())
        
        self.recognition_weights_text.delete(1.0, tk.END)
        self.recognition_weights_text.insert(tk.END, self.perceptron.get_weights_str())
        
        self.log_text.insert(tk.END, f"\n=== Обучение завершено ===\n")
        self.log_text.insert(tk.END, f"Всего эпох: {len(log)}\n")
        self.log_text.insert(tk.END, f"Финальная ошибка: {log[-1]['error']:.6f}\n")
        
        self.progress_label.config(text=f"Обучение завершено! Эпох: {len(log)}")
        
        messagebox.showinfo("Готово", f"Обучение завершено за {len(log)} эпох")
        
    def reset_weights(self):
        if self.perceptron:
            input_size = self.image_size[0] * self.image_size[1]
            num_classes = int(self.num_classes_var.get())
            self.perceptron = Perceptron(input_size, num_classes)
            
            self.weights_text.delete(1.0, tk.END)
            self.weights_text.insert(tk.END, "Веса сброшены\n")
            self.weights_text.insert(tk.END, self.perceptron.get_weights_str())
            
            self.recognition_weights_text.delete(1.0, tk.END)
            self.recognition_weights_text.insert(tk.END, self.perceptron.get_weights_str())
            
    def load_recognition_image(self):
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.png *.jpg *.jpeg *.bmp *.gif"),
                ("Все файлы", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        img = Image.open(file_path)
        img = img.convert('L')
        img = img.resize(self.image_size, Image.Resampling.LANCZOS)
        
        self.current_recognition_image = img
        self.display_recognition_image(img)
        
    def display_recognition_image(self, img):
        display_img = img.resize((200, 200), Image.Resampling.NEAREST)
        photo = ImageTk.PhotoImage(display_img)
        
        self.recognition_canvas.delete("all")
        self.recognition_canvas.create_image(100, 100, image=photo)
        self.recognition_canvas.image = photo
        
    def on_sample_select(self, event):
        selection = self.sample_listbox.curselection()
        if selection:
            idx = selection[0]
            if idx < len(self.images):
                self.current_recognition_image = self.images[idx]['image']
                self.display_recognition_image(self.images[idx]['image'])
                
    def recognize(self):
        if self.perceptron is None:
            messagebox.showerror("Ошибка", "Сначала обучите персептрон")
            return
        
        if self.current_recognition_image is None:
            messagebox.showerror("Ошибка", "Загрузите изображение для распознавания")
            return
        
        img_array = np.array(self.current_recognition_image)
        img_binary = (img_array > 127).astype(float)
        
        predicted_class, raw_outputs, activated_outputs = self.perceptron.predict(img_binary)
        
        class_name = self.class_entries[predicted_class].get() if predicted_class < len(self.class_entries) else f"Класс {predicted_class}"
        self.result_label.config(text=class_name)
        
        self.recognition_details.delete(1.0, tk.END)
        self.recognition_details.insert(tk.END, "=== Результат распознавания ===\n\n")
        self.recognition_details.insert(tk.END, f"Распознанный класс: {predicted_class} ({class_name})\n\n")
        
        self.recognition_details.insert(tk.END, "--- Выходы нейронов ---\n\n")
        
        for i in range(len(raw_outputs)):
            name = self.class_entries[i].get() if i < len(self.class_entries) else f"Класс {i}"
            self.recognition_details.insert(tk.END, f"Нейрон {i} ({name}):\n")
            self.recognition_details.insert(tk.END, f"  До активации (сумма):   {raw_outputs[i]:.6f}\n")
            self.recognition_details.insert(tk.END, f"  После активации:        {activated_outputs[i]}\n\n")
        
        self.recognition_details.insert(tk.END, "--- Входной вектор ---\n")
        self.recognition_details.insert(tk.END, f"Размер: {img_binary.shape}\n")
        self.recognition_details.insert(tk.END, f"Значения:\n{img_binary}\n")


def main():
    root = tk.Tk()
    app = PerceptronApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
