import { getLocale, type Locale } from "../locale.js";
import { phrases as book, type Phrase } from "./phrases.js";

/** Sentences the screen builds around a name or a number. */
const built: Record<string, Phrase> = {
  "Wall {n}": { de: "Wand {n}", ru: "Стена {n}" },
  "Wall {n} (selected)": { de: "Wand {n} (gewählt)", ru: "Стена {n} (выбрана)" },
  "Plan {name}": { de: "Grundriss {name}", ru: "План {name}" },
  "Section of {name}, outside first": { de: "Schnitt von {name}, außen zuerst", ru: "Разрез {name}, снаружи первым" },
  "Section of {name}, underside first": { de: "Schnitt von {name}, Unterseite zuerst", ru: "Разрез {name}, снизу первым" },
  "This sandwich: {mass} kg, {volume} m³.": { de: "Dieser Aufbau: {mass} kg, {volume} m³.", ru: "Этот пирог: {mass} кг, {volume} м³." },
  "House mass {mass} kg.": { de: "Hausmasse {mass} kg.", ru: "Масса дома {mass} кг." },
  "Client pack written to {path}.": { de: "Kundenmappe nach {path} geschrieben.", ru: "Клиентский набор записан в {path}." },
  "Combine any mark M100–M400 with consistency P, frost F, and watertightness W. Set a price per cubic metre in {currency}.": {
    de: "Kombinieren Sie jede Marke M100–M400 mit Konsistenz P, Frost F und Wasserdichtheit W. Setzen Sie einen Preis je Kubikmeter in {currency}.",
    ru: "Сочетайте любую марку M100–M400 с подвижностью P, морозостойкостью F и водонепроницаемостью W. Укажите цену за кубометр в {currency}.",
  },
  "Price per m³ ({currency})": { de: "Preis je m³ ({currency})", ru: "Цена за м³ ({currency})" },
  "Layer {n}, {mm} mm, {title}": { de: "Schicht {n}, {mm} mm, {title}", ru: "Слой {n}, {mm} мм, {title}" },
  "Decrease {label}": { de: "{label} verringern", ru: "Уменьшить: {label}" },
  "Increase {label}": { de: "{label} erhöhen", ru: "Увеличить: {label}" },
  "Delete template {name}": { de: "Vorlage {name} löschen", ru: "Удалить шаблон {name}" },
  "Room {n}": { de: "Raum {n}", ru: "Комната {n}" },
  "Also in {name}.": { de: "Auch in {name}.", ru: "Также в {name}." },
  "Turned {degrees}°.": { de: "Um {degrees}° gedreht.", ru: "Поворот на {degrees}°." },
  "Saved {name}.": { de: "{name} gespeichert.", ru: "{name} сохранено." },
  "Pulled to {mm} mm.": { de: "Auf {mm} mm gezogen.", ru: "Вытянуто до {mm} мм." },
  "Distance {mm} mm.": { de: "Abstand {mm} mm.", ru: "Расстояние {mm} мм." },
  "Framed {mm} mm.": { de: "Rahmen {mm} mm.", ru: "Рамка {mm} мм." },
  "New file {name}": { de: "Neue Datei {name}", ru: "Новый файл {name}" },
  "Imported {name}": { de: "{name} importiert", ru: "Импортировано: {name}" },
  "Opened {name}": { de: "{name} geöffnet", ru: "Открыто: {name}" },
  "Opened {name}.": { de: "{name} geöffnet.", ru: "Открыто: {name}." },
  "Loaded {name}": { de: "{name} geladen", ru: "Загружено: {name}" },
  "Into {name}": { de: "Nach {name}", ru: "В {name}" },
  "{n} rooms": { de: "{n} Räume", ru: "{n} комнат" },
  "{area} m² total": { de: "{area} m² gesamt", ru: "{area} м² всего" },
  "Downloaded {n} files. Unzip the file into your OneDrive or iCloud Drive folder.": {
    de: "{n} Dateien heruntergeladen. Die Datei in den OneDrive- oder iCloud-Drive-Ordner entpacken.",
    ru: "Скачано файлов: {n}. Распакуйте файл в папку OneDrive или iCloud Drive.",
  },
  "I placed {n} parts: {labels}.": {
    de: "Ich habe {n} Teile platziert: {labels}.",
    ru: "Я разместил {n} частей: {labels}.",
  },
  "I switched the layout to {layout}.": {
    de: "Ich habe die Form auf {layout} umgestellt.",
    ru: "Я сменил планировку на {layout}.",
  },
  "I set the finish to {finish}.": {
    de: "Ich habe das Finish auf {finish} gesetzt.",
    ru: "Я поставил отделку {finish}.",
  },
  "I changed the kitchen: {changes}.": {
    de: "Ich habe die Küche geändert: {changes}.",
    ru: "Я изменил кухню: {changes}.",
  },
  "Added {n} files and opened {name}.": {
    de: "{n} Dateien hinzugefügt und {name} geöffnet.",
    ru: "Добавлено файлов: {n}, открыт проект {name}.",
  },
  "{n} problems. ": { de: "{n} Probleme. ", ru: "{n} проблем. " },
  "{n} problems.": { de: "{n} Probleme.", ru: "{n} проблем." },
  "1 problem.": { de: "1 Problem.", ru: "1 проблема." },
  "Click a wall to place the {name}.": { de: "Eine Wand anklicken, um {name} zu setzen.", ru: "Щёлкните стену, чтобы поставить {name}." },
  "Click the plan to place the {name}.": { de: "Den Plan anklicken, um {name} zu setzen.", ru: "Щёлкните план, чтобы поставить {name}." },
  "Click again to leave the {name}.": { de: "Noch einmal klicken, um {name} abzulegen.", ru: "Щёлкните ещё раз, чтобы оставить {name}." },
  "Click inside the room to place the {name}.": { de: "In den Raum klicken, um {name} zu setzen.", ru: "Щёлкните в комнате, чтобы поставить {name}." },
  "{label} is too high to reach.": { de: "{label} ist zu hoch, um heranzureichen.", ru: "{label} слишком высоко." },
  "{label} opens into the wall. Doors should open into the room.": { de: "{label} schlägt in die Wand. Türen schlagen in den Raum auf.", ru: "{label} открывается в стену. Дверь должна открываться в комнату." },
  "{label} is blocked in the corner by {other}. The door cannot swing clear.": { de: "{label} stößt in der Ecke an {other}. Die Tür schlägt nicht frei.", ru: "{label} упирается в углу в {other}. Дверь не открывается свободно." },
  "{a} and {b} hit each other when both are open.": { de: "{a} und {b} stoßen aneinander, wenn beide offen sind.", ru: "{a} и {b} сталкиваются, когда оба открыты." },
  "{label} has no way to reach into the corner.": { de: "{label} lässt sich in der Ecke nicht erreichen.", ru: "До угла в {label} не дотянуться." },
  "{label} overlaps {other}.": { de: "{label} überdeckt {other}.", ru: "{label} перекрывает {other}." },
  "{label} stands in a door.": { de: "{label} steht in einer Tür.", ru: "{label} стоит в двери." },
  "{label} crosses a window.": { de: "{label} kreuzt ein Fenster.", ru: "{label} пересекает окно." },
  "{label} reaches into a window.": { de: "{label} ragt in ein Fenster.", ru: "{label} заходит в окно." },
  "{label} stands in an opening.": { de: "{label} steht in einer Öffnung.", ru: "{label} стоит в проёме." },
  "{label} uses an unknown component.": { de: "{label} nutzt ein unbekanntes Bauteil.", ru: "{label} использует неизвестную деталь." },
  "{label} has no wall fixing.": { de: "{label} ist nicht an der Wand befestigt.", ru: "{label} не закреплено на стене." },
  "{label} door hits {other} when open.": { de: "Die Tür von {label} stößt offen an {other}.", ru: "Дверь {label} в открытом виде задевает {other}." },
  "A {gap} mm gap between {a} and {b} can wedge a hand.": { de: "Ein Spalt von {gap} mm zwischen {a} und {b} kann eine Hand einklemmen.", ru: "Зазор {gap} мм между {a} и {b} может защемить руку." },
  "A {mm} mm gap in the {layer} on the {wall} wall.": {
    de: "Eine Lücke von {mm} mm in der {layer} an der {wall}-Wand.",
    ru: "Пропуск {mm} мм в {layer} на стене {wall}.",
  },
  "floor cabinets": { de: "Unterschrankzeile", ru: "нижнем ряде шкафов" },
  "wall cabinets": { de: "Oberschrankzeile", ru: "верхнем ряде шкафов" },
  "worktop": { de: "Arbeitsplatte", ru: "столешнице" },
  "plinth": { de: "Sockelleiste", ru: "цоколе" },
  "splashback": { de: "Rückwand", ru: "фартуке" },
  "cornice": { de: "Kranzleiste", ru: "карнизе" },
  "An opening sash in the {kind} swings into {label}.": { de: "Ein Flügel im {kind} schlägt in {label}.", ru: "Створка в {kind} открывается в {label}." },
  "room": { de: "Raum", ru: "Комната" },
  "kitchen": { de: "Küche", ru: "Кухня" },
  "bath": { de: "Bad", ru: "Ванная" },
  "playroom": { de: "Spielzimmer", ru: "Игровая" },
  "hall": { de: "Flur", ru: "Холл" },
  "south": { de: "Süden", ru: "Юг" },
  "west": { de: "Westen", ru: "Запад" },
  "east": { de: "Osten", ru: "Восток" },
  "north": { de: "Norden", ru: "Север" },
  "Orbit": { de: "Umkreisen", ru: "Вращение" },
  "{n} selected": { de: "{n} ausgewählt", ru: "{n} выбрано" },
  "1 problem. ": { de: "1 Problem. ", ru: "1 проблема. " },
  "Filled from the room. Change a side to make it uneven.": { de: "Aus dem Raum gefüllt. Eine Seite ändern, um es ungleich zu machen.", ru: "Заполнено по комнате. Измените сторону, чтобы сделать неровно." },
  "Door. Drag along the wall.": { de: "Tür. Entlang der Wand ziehen.", ru: "Дверь. Тяните вдоль стены." },
  "Window. Drag along the wall.": { de: "Fenster. Entlang der Wand ziehen.", ru: "Окно. Тяните вдоль стены." },
  "The clear length between the walls.": { de: "Die lichte Länge zwischen den Wänden.", ru: "Длина в свету между стенами." },
  "The overall length across the walls.": { de: "Die Gesamtlänge über die Wände.", ru: "Полная длина по наружным стенам." },
  "Joint is valid — no fixes needed.": { de: "Die Verbindung ist gültig — nichts zu korrigieren.", ru: "Соединение допустимо — правки не нужны." },
  "No nearby valid joints found.": { de: "Keine gültige Verbindung in der Nähe gefunden.", ru: "Рядом нет допустимого соединения." },
  "Your named starting joints for this topology.": { de: "Ihre benannten Ausgangsverbindungen für diese Topologie.", ru: "Ваши именованные исходные соединения для этой топологии." },
  "Agent proposals, strongest first after host evaluation.": { de: "Vorschläge des Agenten, die stärksten zuerst nach der Prüfung.", ru: "Предложения агента, сначала самые прочные после проверки." },
  "Quick picks, strongest first (open gallery for the full grid).": { de: "Schnellauswahl, die stärksten zuerst (Galerie für das ganze Raster öffnen).", ru: "Быстрый выбор, сначала самые прочные (галерея показывает всю сетку)." },
  "No agent proposals yet — ask the built-in search or another agent. Valid joints are saved in this folder.": { de: "Noch keine Vorschläge — die eingebaute Suche oder einen anderen Agenten fragen. Gültige Verbindungen liegen in diesem Ordner.", ru: "Предложений пока нет — спросите встроенный поиск или другого агента. Допустимые соединения сохраняются в этой папке." },
  "No gallery entries yet — click ↻, ask an agent, or lower resolution.": { de: "Noch keine Galerieeinträge — ↻ klicken, einen Agenten fragen oder die Auflösung senken.", ru: "В галерее пока пусто — нажмите ↻, спросите агента или снизьте разрешение." },
  "Browse wireframe joints in the viewport · {n} designs · click one to start editing": { de: "Drahtmodell-Verbindungen im Ansichtsfenster · {n} Entwürfe · einen anklicken und bearbeiten", ru: "Каркасные соединения в окне · {n} вариантов · щёлкните, чтобы править" },
  "Still captured from the current view.": { de: "Standbild aus der aktuellen Ansicht.", ru: "Кадр с текущего вида." },
  "Restore {name}": { de: "{name} wiederherstellen", ru: "Восстановить {name}" },
  "Corner {n}": { de: "Ecke {n}", ru: "Угол {n}" },
  "Corner {a}-{b}": { de: "Ecke {a}-{b}", ru: "Угол {a}-{b}" },
  "Width along wall {n}": { de: "Breite entlang Wand {n}", ru: "Ширина вдоль стены {n}" },
  "Depth along wall {n}": { de: "Tiefe entlang Wand {n}", ru: "Глубина вдоль стены {n}" },
  "Gallery joint {n}, strength {score}": { de: "Galerieverbindung {n}, Festigkeit {score}", ru: "Соединение галереи {n}, прочность {score}" },
  "Select gallery joint {n}, strength {score}": { de: "Galerieverbindung {n} wählen, Festigkeit {score}", ru: "Выбрать соединение галереи {n}, прочность {score}" },
  "Elevation {wall}": { de: "Ansicht {wall}", ru: "Фасад {wall}" },
  "{name} on the {wall} wall. Drag it on the plan, or type the size here.": { de: "{name} an der Wand {wall}. Auf dem Plan ziehen oder das Maß hier eingeben.", ru: "{name} на стене {wall}. Перетащите на плане или введите размер здесь." },
  "Gap in millimetres": { de: "Spalt in Millimetern", ru: "Зазор в миллиметрах" },
  "Alignment in millimetres": { de: "Flucht in Millimetern", ru: "Выравнивание в миллиметрах" },
  "{count} × {label}": { de: "{count} × {label}", ru: "{count} × {label}" },
  "{count} × {label} {size} mm": { de: "{count} × {label} {size} mm", ru: "{count} × {label} {size} мм" },
  "error": { de: "Fehler", ru: "Ошибка" },
  "warning": { de: "Warnung", ru: "Предупреждение" },
  "info": { de: "Hinweis", ru: "Сведение" },
  "Remove {name}": { de: "{name} entfernen", ru: "Удалить {name}" },
  "Your templates · {n} saved for this topology": { de: "Ihre Vorlagen · {n} für diese Topologie gespeichert", ru: "Ваши шаблоны · {n} для этой топологии" },
  "Pick a starting joint · {n} valid designs · {sort}": { de: "Ausgangsverbindung wählen · {n} gültige Entwürfe · {sort}", ru: "Выберите исходное соединение · {n} допустимых вариантов · {sort}" },
  "sorted by friction area, strongest first": { de: "nach Reibfläche sortiert, die stärksten zuerst", ru: "по площади трения, сначала самые прочные" },
  "sorted by glue / contact area, strongest first": { de: "nach Klebe- / Kontaktfläche sortiert, die stärksten zuerst", ru: "по площади клея и контакта, сначала самые прочные" },
  "sorted by joint strength, strongest first": { de: "nach Festigkeit sortiert, die stärksten zuerst", ru: "по прочности соединения, сначала самые прочные" },
  "Current resolution {n}": { de: "Aktuelle Auflösung {n}", ru: "Текущее разрешение {n}" },
  " · recommended {n}": { de: " · empfohlen {n}", ru: " · рекомендуется {n}" },
  " · {n} timbers": { de: " · {n} Hölzer", ru: " · {n} брусьев" },
  "Use resolution {n}": { de: "Auflösung {n} verwenden", ru: "Использовать разрешение {n}" },
  "Built-in gallery designs for {count} timbers are at resolution {list}. Try resolution {best}.": { de: "Eingebaute Galerieentwürfe für {count} Hölzer liegen bei Auflösung {list}. Auflösung {best} versuchen.", ru: "Встроенные проекты галереи для {count} брусьев есть при разрешении {list}. Попробуйте разрешение {best}." },
  "Head {mm} mm": { de: "Sturz {mm} mm", ru: "Верх {mm} мм" },
  "Studs {section} mm wide at {spacing} mm. One stud is drawn in the frame.": { de: "Ständer {section} mm breit im Abstand von {spacing} mm. Ein Ständer ist im Rahmen gezeichnet.", ru: "Стойки шириной {section} мм с шагом {spacing} мм. Одна стойка нарисована в каркасе." },
  "← Lower": { de: "← Senken", ru: "← Опустить" },
  "↻ Refresh": { de: "↻ Aktualisieren", ru: "↻ Обновить" },
  "Shares {from}–{to} mm with {name}": { de: "Gemeinsam {from}–{to} mm mit {name}", ru: "Общая с {name}: {from}–{to} мм" },
  "Wall {n}, shared with {name}": { de: "Wand {n}, gemeinsam mit {name}", ru: "Стена {n}, общая с {name}" },
  "Holz100 W{n} interior": { de: "Holz100 W{n} innen", ru: "Holz100 W{n} внутренняя" },
  "Holz100 W{n} interior, load-bearing": { de: "Holz100 W{n} innen, tragend", ru: "Holz100 W{n} внутренняя, несущая" },
  "Holz100 W{n} outside, vertical face": { de: "Holz100 W{n} außen, stehende Sicht", ru: "Holz100 W{n} наружная, вертикальная лицевая" },
  "Holz100 W{n} outside, horizontal face": { de: "Holz100 W{n} außen, liegende Sicht", ru: "Holz100 W{n} наружная, горизонтальная лицевая" },
  "Holz100 W{n} outside, Thermo, vertical face": { de: "Holz100 W{n} außen, Thermo, stehende Sicht", ru: "Holz100 W{n} наружная, Thermo, вертикальная лицевая" },
  "Holz100 W{n} outside, Thermo, horizontal face": { de: "Holz100 W{n} außen, Thermo, liegende Sicht", ru: "Holz100 W{n} наружная, Thermo, горизонтальная лицевая" },
  "Holz100 W{n} party wall": { de: "Holz100 W{n} Wohnungstrennwand", ru: "Holz100 W{n} межквартирная" },
  "AAC Planstein {width} × {height}, length {length}, plastered": {
    de: "Porenbeton-Planstein {width} × {height}, Länge {length}, verputzt",
    ru: "Газобетон Planstein {width} × {height}, длина {length}, со штукатуркой",
  },
  "AAC Planstein {width} × {height}, plastered": {
    de: "Porenbeton-Planstein {width} × {height}, verputzt",
    ru: "Газобетон Planstein {width} × {height}, со штукатуркой",
  },
  "AAC Planstein {width} × {height}, length {length}": {
    de: "Porenbeton-Planstein {width} × {height}, Länge {length}",
    ru: "Газобетон Planstein {width} × {height}, длина {length}",
  },
  "AAC Planstein {width} × {height}": {
    de: "Porenbeton-Planstein {width} × {height}",
    ru: "Газобетон Planstein {width} × {height}",
  },
  "The unit is {length} × {height} × {width} mm (length × height × width).": {
    de: "Der Stein ist {length} × {height} × {width} mm (Länge × Höhe × Breite).",
    ru: "Камень {length} × {height} × {width} мм (длина × высота × ширина).",
  },
  "The 1–3 mm thin-bed joint is already in the unit, so the grid is {grid} mm.": {
    de: "Die 1–3 mm Dünnbettfuge ist schon im Stein, das Raster ist {grid} mm.",
    ru: "Тонкий шов 1–3 мм уже учтён в камне, сетка {grid} мм.",
  },
  "Stud wall 150": { de: "Ständerwand 150", ru: "Каркасная стена 150" },
  "Timber frame 220": { de: "Holzrahmen 220", ru: "Деревянный каркас 220" },
  "Masonry 115": { de: "Mauerwerk 115", ru: "Кладка 115" },
  "Masonry 240": { de: "Mauerwerk 240", ru: "Кладка 240" },
  "Cavity masonry": { de: "Zweischaliges Mauerwerk", ru: "Колодцевая кладка" },
  "Concrete 200": { de: "Beton 200", ru: "Бетон 200" },
  "Party stud wall": { de: "Wohnungstrennwand, Ständer", ru: "Межквартирная каркасная стена" },
  "Concrete basement, waterproofed": { de: "Betonkeller, abgedichtet", ru: "Бетонный подвал, с гидроизоляцией" },
  "Masonry basement, waterproofed": { de: "Mauerwerkskeller, abgedichtet", ru: "Каменный подвал, с гидроизоляцией" },
  "Cloud folder": { de: "Cloud-Ordner", ru: "Облачная папка" },
  "Working folder": { de: "Arbeitsordner", ru: "Рабочая папка" },
  "Not set": { de: "Nicht gesetzt", ru: "Не задано" },
  "Choose cloud folder": { de: "Cloud-Ordner wählen", ru: "Выбрать облачную папку" },
  "Choose folder": { de: "Ordner wählen", ru: "Выбрать папку" },
  "Choose a folder to store this project.": {
    de: "Einen Ordner wählen, um dieses Projekt zu speichern.",
    ru: "Выберите папку для хранения этого проекта.",
  },
  "Copying…": { de: "Kopieren…", ru: "Копирование…" },
  "Using this folder. Saves go here; OneDrive, Dropbox, or iCloud Drive copies them.": {
    de: "Dieser Ordner wird verwendet. Speicherungen gehen hierhin; OneDrive, Dropbox oder iCloud Drive kopiert sie.",
    ru: "Используется эта папка. Сохранения пишутся сюда; OneDrive, Dropbox или iCloud Drive их копирует.",
  },
  "Using this folder. Existing projects were copied here.": {
    de: "Dieser Ordner wird verwendet. Vorhandene Projekte wurden hierher kopiert.",
    ru: "Используется эта папка. Существующие проекты скопированы сюда.",
  },
  "Using this folder. Projects from the previous folder were kept alongside what was already here.": {
    de: "Dieser Ordner wird verwendet. Projekte aus dem vorherigen Ordner wurden neben den vorhandenen behalten.",
    ru: "Используется эта папка. Проекты из прежней папки сохранены рядом с уже имеющимися.",
  },
  "Loaded updates from the working folder.": {
    de: "Aktualisierungen aus dem Arbeitsordner geladen.",
    ru: "Загружены обновления из рабочей папки.",
  },
  "One folder for projects, galleries, and settings. Prefer a folder inside OneDrive, Dropbox, or iCloud Drive — WoodStruct writes the files; the cloud app copies them. Chrome, Edge, and the Mac app all use that same folder.": {
    de: "Ein Ordner für Projekte, Galerien und Einstellungen. Am besten ein Ordner in OneDrive, Dropbox oder iCloud Drive — WoodStruct schreibt die Dateien; die Cloud-App kopiert sie. Chrome, Edge und die Mac-App nutzen denselben Ordner.",
    ru: "Одна папка для проектов, галерей и настроек. Лучше папка в OneDrive, Dropbox или iCloud Drive — WoodStruct пишет файлы; облачная программа их копирует. Chrome, Edge и приложение для Mac используют одну и ту же папку.",
  },
  "One folder for projects, galleries, and settings. Prefer OneDrive, Dropbox, or iCloud Drive.": {
    de: "Ein Ordner für Projekte, Galerien und Einstellungen. Am besten OneDrive, Dropbox oder iCloud Drive.",
    ru: "Одна папка для проектов, галерей и настроек. Лучше OneDrive, Dropbox или iCloud Drive.",
  },
  "Safari and Firefox keep data inside the browser. Use Chrome, Edge, or the WoodStruct Mac app with one shared folder for continuous sync. Here you can import a folder once or use Download as ZIP.": {
    de: "Safari und Firefox halten Daten im Browser. Chrome, Edge oder die WoodStruct-Mac-App mit einem gemeinsamen Ordner für durchgängigen Abgleich verwenden. Hier Ordner einmal importieren oder „Als ZIP herunterladen“.",
    ru: "Safari и Firefox хранят данные в браузере. Для постоянной синхронизации используйте Chrome, Edge или приложение WoodStruct для Mac с одной общей папкой. Здесь можно один раз импортировать папку или «Скачать как ZIP».",
  },
  "Safari and Firefox keep data inside the browser. Use Chrome, Edge, or the Mac app for a live shared folder.": {
    de: "Safari und Firefox halten Daten im Browser. Chrome, Edge oder die Mac-App für einen gemeinsamen Live-Ordner verwenden.",
    ru: "Safari и Firefox хранят данные в браузере. Для общей живой папки используйте Chrome, Edge или приложение для Mac.",
  },
  "Safari and Firefox cannot keep a live folder. Use Chrome, Edge, or the WoodStruct Mac app so the same folder stays in sync. This import is a one-shot copy into the browser.": {
    de: "Safari und Firefox können keinen laufenden Ordner halten. Chrome, Edge oder die WoodStruct-Mac-App verwenden, damit derselbe Ordner abgeglichen bleibt. Dieser Import ist eine einmalige Kopie in den Browser.",
    ru: "Safari и Firefox не могут держать живую папку. Используйте Chrome, Edge или приложение WoodStruct для Mac, чтобы одна папка оставалась в синхронизации. Этот импорт — разовая копия в браузер.",
  },
  "ZIP is a backup or a way to move the folder once. Prefer Choose folder so Chrome, Edge, and the Mac app share one live folder.": {
    de: "ZIP ist eine Sicherung oder ein einmaliger Umzug. Besser „Ordner wählen“, damit Chrome, Edge und die Mac-App einen laufenden Ordner teilen.",
    ru: "ZIP — резервная копия или разовый перенос. Лучше «Выбрать папку», чтобы Chrome, Edge и приложение для Mac делили одну живую папку.",
  },
  "Using this cloud folder. Existing projects were copied here when the previous folder had data.": {
    de: "Dieser Cloud-Ordner wird verwendet. Vorhandene Projekte wurden hierher kopiert, wenn der vorherige Ordner Daten hatte.",
    ru: "Используется эта облачная папка. Существующие проекты скопированы сюда, если в прежней папке были данные.",
  },
  "Using this cloud folder. Saves go here; Dropbox or iCloud Drive copies them. Projects load from disk on demand.": {
    de: "Dieser Cloud-Ordner wird verwendet. Speicherungen gehen hierhin; Dropbox oder iCloud Drive kopiert sie. Projekte werden bei Bedarf von der Festplatte geladen.",
    ru: "Используется эта облачная папка. Сохранения пишутся сюда; Dropbox или iCloud Drive их копирует. Проекты загружаются с диска по мере надобности.",
  },
  "Safari and Firefox cannot keep a live cloud folder. Use Chrome, Edge, or the WoodStruct Mac app for continuous sync. This import is a one-shot copy into the browser.": {
    de: "Safari und Firefox können keinen laufenden Cloud-Ordner halten. Chrome, Edge oder die WoodStruct-Mac-App für durchgängigen Abgleich verwenden. Dieser Import ist eine einmalige Kopie in den Browser.",
    ru: "Safari и Firefox не могут держать живую облачную папку. Для постоянной синхронизации используйте Chrome, Edge или приложение WoodStruct для Mac. Этот импорт — разовая копия в браузер.",
  },
  "Choose a folder on this computer that Dropbox, iCloud Drive, or OneDrive already copies. WoodStruct writes there live; the cloud app syncs. Browser storage is not kept as a second copy.": {
    de: "Einen Ordner auf diesem Computer wählen, den Dropbox, iCloud Drive oder OneDrive bereits kopiert. WoodStruct schreibt dort live; die Cloud-App gleicht ab. Es bleibt keine zweite Kopie im Browser.",
    ru: "Выберите папку на этом компьютере, которую уже копирует Dropbox, iCloud Drive или OneDrive. WoodStruct пишет туда напрямую; облачная программа синхронизирует. Второй копии в браузере нет.",
  },
  "Safari and Firefox cannot keep a live cloud folder. Use Chrome, Edge, or the WoodStruct Mac app so saves stay in sync with Dropbox or iCloud. Here you can only import a one-shot copy or use Download as ZIP.": {
    de: "Safari und Firefox können keinen laufenden Cloud-Ordner halten. Chrome, Edge oder die WoodStruct-Mac-App verwenden, damit Speicherungen mit Dropbox oder iCloud abgeglichen bleiben. Hier nur einmaliger Import oder „Als ZIP herunterladen“.",
    ru: "Safari и Firefox не могут держать живую облачную папку. Используйте Chrome, Edge или приложение WoodStruct для Mac, чтобы сохранения оставались в синхронизации с Dropbox или iCloud. Здесь только разовый импорт или «Скачать как ZIP».",
  },
  "Imported the folder into this browser. Saves stay here — use Download as ZIP to put a copy back into Dropbox or iCloud Drive.": {
    de: "Ordner in diesen Browser importiert. Speicherungen bleiben hier — mit „Als ZIP herunterladen“ eine Kopie zurück in Dropbox oder iCloud Drive legen.",
    ru: "Папка импортирована в этот браузер. Сохранения остаются здесь — «Скачать как ZIP», чтобы положить копию обратно в Dropbox или iCloud Drive.",
  },
  "Choose a folder on this computer that Dropbox, iCloud Drive, or OneDrive already copies. On a new computer, choose the synced folder to open its projects. After browser work, choose a folder to copy everything into it. In Safari or Firefox the folder is imported into the browser; use Download as ZIP to write back. The path is stored in settings.json and travels with Download as ZIP.": {
    de: "Einen Ordner auf diesem Computer wählen, den Dropbox, iCloud Drive oder OneDrive bereits kopiert. Auf einem neuen Computer den synchronisierten Ordner wählen, um dessen Projekte zu öffnen. Nach Arbeit im Browser einen Ordner wählen, um alles dorthin zu kopieren. In Safari oder Firefox wird der Ordner in den Browser importiert; mit „Als ZIP herunterladen“ wieder zurückschreiben. Der Pfad liegt in settings.json und wandert mit „Als ZIP herunterladen“.",
    ru: "Выберите папку на этом компьютере, которую уже копирует Dropbox, iCloud Drive или OneDrive. На новом компьютере выберите синхронизированную папку, чтобы открыть её проекты. После работы в браузере выберите папку, чтобы скопировать туда всё. В Safari или Firefox папка импортируется в браузер; «Скачать как ZIP» записывает копию обратно. Путь хранится в settings.json и попадает в «Скачать как ZIP».",
  },
  "Optional. Remember a folder on this computer that Dropbox or iCloud Drive already copies. WoodStruct does not upload or sync. Clear the path to unset it.": {
    de: "Optional. Einen Ordner auf diesem Computer merken, den Dropbox oder iCloud Drive bereits kopiert. WoodStruct lädt nichts hoch und gleicht nichts ab. Pfad leeren, um ihn zu entfernen.",
    ru: "Необязательно. Запомнить папку на этом компьютере, которую уже копирует Dropbox или iCloud Drive. WoodStruct ничего не отправляет и не синхронизирует. Очистите путь, чтобы сбросить.",
  },
  "A folder on this computer, such as one inside iCloud Drive or Dropbox. WoodStruct remembers the path and does not upload or sync. The program from the cloud provider copies the folder.": {
    de: "Ein Ordner auf diesem Computer, zum Beispiel in iCloud Drive oder Dropbox. WoodStruct merkt sich den Pfad und lädt nichts hoch und gleicht nichts ab. Das Programm des Cloud-Anbieters kopiert den Ordner.",
    ru: "Папка на этом компьютере, например в iCloud Drive или Dropbox. WoodStruct запоминает путь и ничего не отправляет и не синхронизирует. Программа облачного сервиса копирует папку.",
  },
  "Choose a folder on this computer. WoodStruct does not sync.": {
    de: "Einen Ordner auf diesem Computer wählen. WoodStruct gleicht nichts ab.",
    ru: "Выберите папку на этом компьютере. WoodStruct не синхронизирует.",
  },
  "This browser cannot choose a real folder. Import the folder instead, or use Chrome or Edge.": {
    de: "Dieser Browser kann keinen echten Ordner wählen. Ordner importieren oder Chrome bzw. Edge verwenden.",
    ru: "Этот браузер не может выбрать настоящую папку. Импортируйте папку или используйте Chrome или Edge.",
  },
  "/Users/you/Dropbox/WoodStruct": {
    de: "/Users/you/Dropbox/WoodStruct",
    ru: "/Users/you/Dropbox/WoodStruct",
  },
};

const phrases: Record<string, Phrase> = {
  ...book,
  ...built,
  };

const templateKeys = Object.keys(phrases)
  .filter((key) => key.includes("{") && key.replace(/\{[^}]+\}/g, "").trim().length >= 3)
  .sort((a, b) => b.length - a.length);

/** The phrase for this language. English is the key. An unknown phrase stays in English. */
export function translatePhrase(text: string, vars?: Record<string, string | number>): string {
  if (!text) return text;
  const locale = getLocale();
  if (vars) return fill(lookup(locale, text), vars);
  if (locale === "en") return text;
  const exact = phrases[text];
  if (exact) return exact[locale];
  for (const key of templateKeys) {
    const matched = matchTemplate(key, text);
    if (!matched) continue;
    return fill(phrases[key]![locale], matched);
  }
  const sentences = translateSentences(locale, text);
  if (sentences) return sentences;
  return text;
}

function lookup(locale: Locale, english: string): string {
  if (locale === "en") return english;
  return phrases[english]?.[locale] ?? english;
}

function fill(template: string, vars: Record<string, string | number>): string {
  return template.replace(/\{(\w+)\}/g, (token, name: string) => {
    const value = vars[name];
    if (value === undefined) return token;
    if (typeof value === "number") return String(value);
    return translatePhrase(value);
  });
}

function matchTemplate(template: string, message: string): Record<string, string> | null {
  const names: string[] = [];
  const pattern = template.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\\\{(\w+)\\\}/g, (_match, name: string) => {
    names.push(name);
    return "(.+?)";
  });
  const matched = new RegExp(`^${pattern}$`).exec(message);
  if (!matched) return null;
  const vars: Record<string, string> = {};
  names.forEach((name, index) => {
    vars[name] = matched[index + 1] ?? "";
  });
  return vars;
}

/** A wall note is several English sentences joined together. Translate each one we know. */
function translateSentences(locale: Exclude<Locale, "en"> | Locale, text: string): string | null {
  if (locale === "en" || !text.includes(". ")) return null;
  const parts = text.split(/(?<=\.)\s+/);
  if (parts.length < 2) return null;
  let known = 0;
  const translated = parts.map((part) => {
    const phrase = phrases[part];
    if (!phrase) return part;
    known += 1;
    return phrase[locale];
  });
  if (known === 0) return null;
  return translated.join(" ");
}

/** True when this English sentence has a German and a Russian column. */
export function knownPhrase(text: string): boolean {
  return Object.prototype.hasOwnProperty.call(phrases, text);
}
