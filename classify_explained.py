"""Поиск карандашей и крышек по форме."""  # Краткое описание программы.
import cv2  # OpenCV ищет границы, измеряет и рисует контуры.
import numpy as np  # NumPy работает с изображениями как с массивами чисел. Сокращаем имя до np.
from lab_io import BASE, run  # Берём из lab_io путь к папке задания и функцию запуска.

COLORS = {'pencil': (25, 175, 0), 'cap': (0, 85, 250)}  # Цвета в порядке BGR. Карандаш зелёный, крышка оранжевая.


def find_contours(image, stages=None):  # Ищем контуры. В stages можно передать словарь для сохранения этапов.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Заменяем три канала цвета одним каналом яркости.
    blur = cv2.GaussianBlur(gray, (3, 3), 1.2)  # Слегка подавляем шум. Окно 3 × 3, параметр сглаживания σ = 1,2.
    soft = cv2.GaussianBlur(gray, (13, 13), 4)  # Сильнее размываем тот же серый кадр, чтобы убрать мелкие детали.
    edges = cv2.Canny(blur, 20, 60)  # Кэнни ищет границы с нижним порогом 20 и верхним 60.
    weak = cv2.Canny(soft, 10, 30)  # Снижаем пороги, чтобы найти слабые границы после сильного размытия.
    _, dark = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # Оцу выбирает порог. Тёмные участки станут белыми.
    if stages is not None:  # Проверяем, нужно ли сохранить кадры 02–04.
        stages.update({'02_gray_blur': blur, '03_canny': edges, '04_otsu': dark})  # Запоминаем три кадра для примера 21.

    contours = []  # Сюда соберём контуры, найденные тремя способами.
    for layer, size in [(edges, 7), (weak, 9), (dark, 5)]:  # Для каждого изображения берём свой размер окна.
        kernel = np.ones((size, size), np.uint8)  # Создаём квадрат из единиц. uint8 означает целые числа от 0 до 255.
        closed = cv2.morphologyEx(layer, cv2.MORPH_CLOSE, kernel)  # Замыкание соединяет небольшие разрывы границ.
        found, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)  # Берём все контуры, включая внутренние.
        contours.extend(found)  # Добавляем каждый найденный контур в общий список.
    return sorted(contours, key=cv2.contourArea, reverse=True)  # Сортируем по площади от большей к меньшей.


def looks_empty(image, center, diameter):  # Проверяем, похож ли центр круглого предмета на фон.
    x, y = map(int, center)  # Переводим координаты центра в целые номера пикселей.
    h, w = image.shape[:2]  # Первые два размера массива — высота и ширина фото.
    r = round(0.60 * diameter)  # От центра отступаем чуть больше радиуса, чтобы выйти за край предмета.
    outside = [image[y, max(0, x-r)], image[y, min(w-1, x+r)],  # Берём цвета слева и справа. Ограничиваем x краями кадра.
               image[max(0, y-r), x], image[min(h-1, y+r), x]]  # Берём цвета сверху и снизу. В массиве сначала идёт y, затем x.
    background = np.median(outside, axis=0)  # Находим медиану четырёх значений отдельно для каждого канала цвета.
    return np.linalg.norm(image[y, x] - background) < 25  # Если цвета близки, возвращаем True. Порог 25 подобран вручную.


def classify(image, contour):  # Проверяем размер и форму одного контура.
    area = cv2.contourArea(contour)  # Измеряем площадь внутри контура в квадратных пикселях.
    h, w = image.shape[:2]  # Первые два размера массива — высота и ширина фото.
    if not 0.004 * h * w <= area <= 0.85 * h * w:  # Оставляем площади от 0,4 до 85 % кадра. На фото 21 таких контуров 33.
        return None  # Слишком мелкие детали и слишком крупный фон пропускаем.

    rect = cv2.minAreaRect(contour)  # Строим рамку один раз. В ней есть центр, размеры и угол поворота.
    width, length = sorted(rect[1])  # В rect[1] лежат две стороны рамки. Сначала берём меньшую.
    elongation = length / width  # Удлинённость. У карандаша на фото 21 длина в 20,61 раза больше ширины.
    fill = area / (length * width)  # Заполнение. У карандаша оно равно 0,857, то есть 85,7 %.
    outline = cv2.approxPolyDP(contour, 0.012 * width, True)  # Сглаживаем зубцы с допуском 1,2 % ширины рамки.
    smooth_area = cv2.contourArea(outline)  # Находим площадь S сглаженного контура.
    if smooth_area == 0:  # Проверяем, можно ли делить на эту площадь.
        return None  # Пропускаем контур с нулевой площадью.
    compactness = cv2.arcLength(outline, True) ** 2 / smooth_area  # Компактность P² / S. У круга около 12,57.

    if 8.5 <= elongation <= 40 and 40 <= compactness <= 150 and fill >= 0.55:  # Карандаш должен пройти все три проверки.
        label = 'pencil'  # Запоминаем класс вытянутого предмета.
    elif elongation <= 1.25 and compactness <= 16 and 0.60 <= fill <= 0.85:  # У крышки стороны близки, форма похожа на круг.
        if looks_empty(image, rect[0], length):  # В rect[0] лежит центр. Сравниваем его цвет с фоном.
            return None  # Исключаем вероятное кольцо.
        label = 'cap'  # Круглый предмет прошёл проверку на крышку.
    else:  # Сюда попадают контуры, не подошедшие ни под одно правило.
        return None  # Эта форма не подходит ни одному классу.

    row = dict(label=label, elongation=round(elongation, 2), compactness=round(compactness, 2),  # Класс и два признака для CSV.
               fill=round(fill, 3), length=round(length, 2), width=round(width, 2))  # Доля заполнения и размеры рамки в пикселях.
    return contour, rect, row  # Возвращаем сам контур, его рамку и строку таблицы.


def analyze(image, stages=None):  # Главная функция обработки одного снимка. С неё удобно начинать разбор.
    contours = find_contours(image, stages)  # На фото 21 получаем 258 контуров, начиная с самых крупных.
    candidates = []  # Здесь будут храниться подходящие контуры, их рамки и признаки.
    for contour in contours:  # Берём контуры по одному.
        item = classify(image, contour)  # Получаем три значения вместе или None, если форма не подошла.
        if item:  # Если классификация прошла успешно, оставляем предмет.
            candidates.append(item)  # На фото 21 в список попадают семь кандидатов.
    has_cap = any(row['label'] == 'cap' for _, _, row in candidates)  # Есть ли хотя бы одна возможная крышка?

    result = image.copy()  # Рисуем на копии, чтобы оставить исходную фотографию без изменений.
    accepted = []  # Здесь будут контуры уже принятых предметов.
    rows = []  # Здесь будут строки итоговой таблицы.
    boxes = []  # Сюда добавим углы рамок для пятого кадра.
    for contour, rect, row in candidates:  # Разбираем каждого кандидата на три части.
        short_pencil = row['label'] == 'pencil' and row['length'] < max(image.shape[:2]) / 2  # Длина меньше половины длинной стороны кадра?
        if short_pencil and (not has_cap or row['fill'] < 0.80):  # Короткому карандашу нужны крышка в кадре и заполнение от 80 %.
            continue  # Иначе пропускаем его и берём следующий контур.
        if any(cv2.pointPolygonTest(other, rect[0], False) >= 0 for other in accepted):  # Центр уже в принятом контуре или на его краю?
            continue  # Пропускаем повтор.
        accepted.append(contour)  # Запоминаем контур для дальнейшей проверки повторов.
        rows.append(row)  # Добавляем измерения предмета в итоговую таблицу.
        cv2.drawContours(result, [contour], -1, COLORS[row['label']], 3)  # Цвет зависит от класса. Толщина линии 3 пикселя.
        if stages is not None:  # Углы рамки нужны только для показа этапов.
            boxes.append(cv2.boxPoints(rect).astype(int))  # Получаем четыре вершины рамки в пикселях.

    if stages is not None:  # Готовим пятый кадр, если запросили этапы обработки.
        frame = np.zeros_like(image)  # Создаём чёрный фон того же размера, что и исходное фото.
        cv2.drawContours(frame, accepted, -1, (255, 255, 255), cv2.FILLED)  # Заливаем силуэты белым цветом.
        stages['05_boxes'] = cv2.drawContours(frame, boxes, -1, (0, 0, 255), 2)  # Добавляем красные рамки и запоминаем кадр.
    return contours, result, rows  # Возвращаем все контуры, результат и таблицу принятых предметов.


if __name__ == '__main__':  # Запускаем программу, только если файл открыт как скрипт.
    run(analyze)  # Функция run читает фотографии, вызывает analyze и записывает файлы.
