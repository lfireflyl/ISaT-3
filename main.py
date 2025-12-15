import os
import requests
import json
import base64
from pathlib import Path

# Конфигурация

MODEL_QWEN = "Qwen/Qwen3-VL-30B-A3B-Instruct:novita"
MODEL_EYE = "CohereLabs/aya-vision-32b:cohere"
API_URL = "https://router.huggingface.co/v1/chat/completions"

PHOTOS_DIR = "photos"
CLASSES = ["f1", "f4"]

def encode_image_to_base64(image_path):
    """Конвертируем изображение в base64"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')

def ask_model(image_base64, image_path, model_name):
    """Общая функция для запроса к любой модели с поддержкой изображений"""
    headers = {
        "Authorization": f"Bearer {HF}",
        "Content-Type": "application/json"
    }
    
    prompt = """Это болид Формулы 1 или Формулы 4? 
Ответь строго одним словом: 'formula1' или 'formula4'. 
Не добавляй пояснений, только одно слово."""
    
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    }
                ]
            }
        ],
        "max_tokens": 10,
        "temperature": 0.1
    }
    
    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        answer = result['choices'][0]['message']['content'].strip().lower()
        
        # Очищаем ответ (оставляем только formula1 или formula2)
        if "formula1" in answer:
            return "formula1"
        elif "formula4" in answer:
            return "formula4"
        else:
            return answer  # возвращаем как есть, если не нашли ключевые слова
            
    except Exception as e:
        print(f"  Ошибка {model_name.split('/')[-1]}: {str(e)[:100]}...")
        if response and hasattr(response, 'text'):
            print(f"  Ответ API: {response.text[:200]}...")
        return "error"

def main():
    print("=" * 50)
    print("Классификатор болидов F1/F4")
    print("=" * 50)
    print(f"Модели: Qwen3-VL vs EYE")
    print("=" * 50)
    
    # Собираем все изображения
    images = []
    for class_name in CLASSES:
        class_dir = Path(PHOTOS_DIR) / class_name
        if class_dir.exists():
            # Ищем все изображения
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG", "*.webp"]:
                for img_file in class_dir.glob(ext):
                    images.append({
                        "path": img_file,
                        "true_class": class_name,
                        "true_label": "formula1" if class_name == "f1" else "formula4"
                    })
    
    # Ограничиваем выборку (30 изображений)
    if len(images) > 30:
        images = images[:30]
        print(f"Ограничили до 30 изображений (было {len(images)})")
    else:
        print(f"Найдено {len(images)} изображений")
    
    if len(images) == 0:
        print("Ошибка: нет изображений в папках 'photos/f1/' и 'photos/f4/'")
        print("Проверьте:")
        print("1. Существуют ли папки photos/f1/ и photos/f4/")
        print("2. Есть ли в них файлы .jpg, .jpeg или .png")
        return
    
    # Результаты
    results = []
    
    # Проходим по всем изображениям
    for i, img_info in enumerate(images):
        print(f"\n[{i+1}/{len(images)}] Анализ: {img_info['path'].name}")
        print(f"  Истинный класс: {img_info['true_label']}")
        
        # Кодируем изображение
        try:
            image_base64 = encode_image_to_base64(img_info['path'])
        except Exception as e:
            print(f"  Ошибка чтения файла: {e}")
            continue
        
        # Запрос к Qwen
        print("  Запрос к Qwen...")
        qwen_answer = ask_model(image_base64, img_info['path'].name, MODEL_QWEN)
        
        # Запрос к EYE
        print("  Запрос к EYE...")
        EYE_answer = ask_model(image_base64, img_info['path'].name, MODEL_EYE)
        
        # Определяем правильность
        qwen_match = (qwen_answer == img_info['true_label'])
        EYE_match = (EYE_answer == img_info['true_label'])
        
        # Сохраняем результат
        results.append({
            "image": img_info['path'].name,
            "true_class": img_info['true_label'],
            "qwen_answer": qwen_answer,
            "qwen_correct": qwen_match,
            "EYE_answer": EYE_answer,
            "EYE_correct": EYE_match
        })
        
        print(f"  Qwen: {qwen_answer} ({'✓' if qwen_match else '✗'})")
        print(f"  EYE: {EYE_answer} ({'✓' if EYE_match else '✗'})")
    
    # Статистика
    print("\n" + "=" * 50)
    print("РЕЗУЛЬТАТЫ:")
    print("=" * 50)
    
    qwen_correct_count = sum(1 for r in results if r["qwen_correct"])
    EYE_correct_count = sum(1 for r in results if r["EYE_correct"])
    
    total = len(results)
    
    print(f"Всего изображений: {total}")
    print(f"\n--- Qwen3-VL-30B-A3B-Instruct ---")
    print(f"Правильных ответов: {qwen_correct_count}/{total}")
    print(f"Точность: {qwen_correct_count/total*100:.1f}%" if total > 0 else "Точность: 0%")
    
    print(f"\n--- EYE-4.1V-9B-Thinking ---")
    print(f"Правильных ответов: {EYE_correct_count}/{total}")
    print(f"Точность: {EYE_correct_count/total*100:.1f}%" if total > 0 else "Точность: 0%")
    
    # Сравнение
    print("\n" + "=" * 50)
    print("СРАВНЕНИЕ МОДЕЛЕЙ:")
    print("=" * 50)
    
    if total > 0:
        qwen_acc = qwen_correct_count/total*100
        EYE_acc = EYE_correct_count/total*100
        
        if qwen_acc > EYE_acc:
            diff = qwen_acc - EYE_acc
            print(f"✅ Qwen3-VL лучше на {diff:.1f}%")
        elif EYE_acc > qwen_acc:
            diff = EYE_acc - qwen_acc
            print(f"✅ EYE-4.1V лучше на {diff:.1f}%")
        else:
            print("⚡ Модели показали одинаковую точность")
        
        # Дополнительная статистика
        print(f"\nРаспределение ответов:")
        
        # Считаем типы ответов
        qwen_types = {}
        EYE_types = {}
        
        for r in results:
            qwen_ans = r["qwen_answer"]
            EYE_ans = r["EYE_answer"]
            
            qwen_types[qwen_ans] = qwen_types.get(qwen_ans, 0) + 1
            EYE_types[EYE_ans] = EYE_types.get(EYE_ans, 0) + 1
        
        print(f"Qwen: {dict(qwen_types)}")
        print(f"EYE: {dict(EYE_types)}")
    
    # Детализация
    print("\n" + "=" * 50)
    print("ДЕТАЛЬНЫЕ РЕЗУЛЬТАТЫ:")
    print("=" * 50)
    
    for i, result in enumerate(results):
        status_qwen = "✓" if result['qwen_correct'] else "✗"
        status_EYE = "✓" if result['EYE_correct'] else "✗"
        
        print(f"{i+1:2d}. {result['image']:20} | "
              f"Истина: {result['true_class']:8} | "
              f"Qwen: {result['qwen_answer']:10} {status_qwen} | "
              f"EYE: {result['EYE_answer']:10} {status_EYE}")
    
    # Сохранение результатов в файл
    try:
        with open("results.json", "w", encoding="utf-8") as f:
            json.dump({
                "models": {
                    "qwen": MODEL_QWEN,
                    "EYE": MODEL_EYE
                },
                "statistics": {
                    "total_images": total,
                    "qwen_accuracy": f"{qwen_correct_count/total*100:.1f}%" if total > 0 else "0%",
                    "EYE_accuracy": f"{EYE_correct_count/total*100:.1f}%" if total > 0 else "0%",
                    "qwen_correct": qwen_correct_count,
                    "EYE_correct": EYE_correct_count
                },
                "results": results
            }, f, ensure_ascii=False, indent=2)
        print(f"\n✅ Результаты сохранены в файл 'results.json'")
    except Exception as e:
        print(f"\n⚠️ Не удалось сохранить результаты: {e}")

if __name__ == "__main__":
    main()