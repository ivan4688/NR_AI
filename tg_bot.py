import os
import json
import csv
import asyncio
from datetime import datetime
import shutil

from aiogram import Bot, Dispatcher, F
from aiogram.types import Message, ReplyKeyboardMarkup, KeyboardButton, FSInputFile
from aiogram.filters import Command
from aiogram.exceptions import TelegramForbiddenError
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from PIL import Image

from new_generator import generate_images_
from main import load_model_for_inference, infer_image
from infer_tg import load_model_for_inferencer, infer_imager
from generator import generate_images


# === Настройки ===
ADMINS = ["VanYyOp"]
OLD_MODEL_PATH = "9999_black_white_model.pt"
NEW_MODEL_PATH = "99999_all_model.pt"
LOG_FILE = "logs.csv"
USERS_FILE = "users.json"

with open("tg_api.json", "r") as f:
    token = json.load(f)

bot = Bot(token=token)
dp = Dispatcher(storage=MemoryStorage())

# Загружаем модели
old_model = load_model_for_inference(OLD_MODEL_PATH)
new_model = load_model_for_inferencer(NEW_MODEL_PATH, "cpu", model_type="new")


# === Работа с файлами ===
if os.path.exists(USERS_FILE):
    with open(USERS_FILE, "r", encoding="utf-8") as f:
        users = json.load(f)
else:
    users = []


def save_users():
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)


def find_user(user_id):
    for u in users:
        if u["id"] == user_id:
            return u
    return None


def log_interaction(user_id, username, message, response):
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            user_id,
            username,
            message,
            response
        ])


class UserState(StatesGroup):
    choosing_model = State()
    choosing_action = State()
    waiting_image = State()


# === Хендлеры ===
@dp.message(Command("start"))
async def handle_start(message: Message, state: FSMContext):
    user = find_user(message.from_user.id)
    if not user:
        user = {"id": message.from_user.id, "username": message.from_user.username, "subscribed": True}
        users.append(user)
        save_users()

    await state.set_state(UserState.choosing_model)

    markup = ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="Старая модель 📚"),
             KeyboardButton(text="Новая модель ✨")]
        ],
        resize_keyboard=True
    )
    await message.answer("Привет 👋 Я ИИ для распознавания цифр!\nВыбери модель:", reply_markup=markup)


@dp.message(UserState.choosing_model, F.text.in_(["Старая модель 📚", "Новая модель ✨"]))
async def choose_model(message: Message, state: FSMContext):
    folder = "tg"
    if os.path.exists(folder):
        shutil.rmtree(folder)

    model = "old" if message.text.startswith("Старая") else "new"
    await state.update_data(model=model)
    await state.set_state(UserState.choosing_action)

    markup = ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="Сгенерировать картинку 👀"),
             KeyboardButton(text="У меня есть своя 😎")]
        ],
        resize_keyboard=True
    )
    await message.answer("Окей, выбери действие ⏬", reply_markup=markup)


@dp.message(UserState.choosing_action, F.text == "Сгенерировать картинку 👀")
async def handle_generate(message: Message, state: FSMContext):
    data = await state.get_data()
    model = data["model"]
    folder = "tg"
    if os.path.exists(folder):
        shutil.rmtree(folder)
    else:
        pass
    os.makedirs("tg", exist_ok=True)

    if model == "old":
        generate_images(n_images=1, size=128, num_min=0, num_max=9999, out_dir="tg")
    else:
        generate_images_(n_images=1, size=128, num_min=0, num_max=99999, out_dir="tg")

    fname = os.listdir("tg")[0]
    img_path = os.path.join("tg", fname)

    markup = ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text="Предсказать 🤳"), KeyboardButton(text="Назад")]],
        resize_keyboard=True
    )
    await message.answer_photo(FSInputFile(img_path), caption="Вот сгенерированная картинка!")
    await message.answer("Что делаем?", reply_markup=markup)

    log_interaction(message.from_user.id, message.from_user.username, message.text, f"Сгенерирована {fname}")


@dp.message(UserState.choosing_action, F.text == "У меня есть своя 😎")
async def handle_own_image_request(message: Message, state: FSMContext):
    await state.set_state(UserState.waiting_image)
    await message.answer("Пришлите картинку с числом (128x128, PNG/JPG)")
    log_interaction(message.from_user.id, message.from_user.username, message.text, "Запросил загрузку картинки")


@dp.message(F.photo, UserState.waiting_image)
async def handle_photo(message: Message, state: FSMContext):
    data = await state.get_data()
    model = data["model"]

    file = await bot.get_file(message.photo[-1].file_id)
    downloaded = await bot.download_file(file.file_path)

    os.makedirs("uploads", exist_ok=True)
    path = f"uploads/{message.from_user.id}_{int(datetime.now().timestamp())}.png"
    with open(path, "wb") as f:
        f.write(downloaded.read())

    img = Image.open(path).convert("L")

    if model == "old":
        pred = infer_image(old_model, img)
    else:
        pred = infer_imager(new_model, img, "new")

    markup = ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text="Верно ✔"), KeyboardButton(text="Неверно ❌"), KeyboardButton(text="Назад")]],
        resize_keyboard=True
    )
    await message.answer(f"ИИ предсказал: {pred}", reply_markup=markup)
    log_interaction(message.from_user.id, message.from_user.username, "<photo>", f"ИИ предсказал {pred}")


@dp.message(F.text == "Предсказать 🤳")
async def handle_predict(message: Message, state: FSMContext):
    data = await state.get_data()
    model = data["model"]

    files = os.listdir("tg")
    if not files:
        await message.answer("Нет доступных картинок.")
        return

    img_path = os.path.join("tg", files[0])
    img = Image.open(img_path).convert("L")

    if model == "old":
        pred = infer_image(old_model, img)
    else:
        pred = infer_imager(new_model, img, "new")

    markup = ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text="Верно ✔"), KeyboardButton(text="Неверно ❌"), KeyboardButton(text="Назад")]],
        resize_keyboard=True
    )
    await message.answer(f"ИИ предсказал: {pred}", reply_markup=markup)
    log_interaction(message.from_user.id, message.from_user.username, message.text, f"ИИ предсказал {pred}")


@dp.message(F.text.in_(["Верно ✔", "Неверно ❌", "Назад"]))
async def handle_feedback(message: Message, state: FSMContext):
    await state.set_state(UserState.choosing_action)
    markup = ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="Сгенерировать картинку 👀"),
             KeyboardButton(text="У меня есть своя 😎")]
        ],
        resize_keyboard=True
    )
    await message.answer("Возврат в меню.\nВыберите действие:", reply_markup=markup)
    log_interaction(message.from_user.id, message.from_user.username, message.text, "Возврат в меню")

@dp.message(Command("alarm"))
async def handle_alarm(message: Message):
    user = find_user(message.from_user.id)
    if not user:
        user = {"id": message.from_user.id, "username": message.from_user.username, "subscribed": True}
        users.append(user)

    subscribed = user.get("subscribed", True)

    if subscribed:
        user["subscribed"] = False
        await message.answer("🚫 Вы отказались получать объявления.")
    else:
        user["subscribed"] = True
        await message.answer("✅ Вы снова будете получать объявления.")

    save_users()
    log_interaction(message.from_user.id, message.from_user.username, "/alarm", f"subscribed={user['subscribed']}")


# === Админ-команды ===
@dp.message(Command("bc"))
async def handle_broadcast(message: Message):
    if message.from_user.username not in ADMINS:
        return

    text = message.text.replace("/bc", "").strip()
    if not text:
        await message.answer("Использование: /bc <сообщение>")
        return

    for user in users:
        if not user.get("subscribed", True):
            continue

        try:
            await bot.send_message(user["id"], text)
            await asyncio.sleep(0.05)
        except TelegramForbiddenError:
            print(f"Не удалось отправить {user['id']} (заблокировал бота)")
        except Exception as e:
            print(f"Ошибка при отправке {user['id']}: {e}")

    log_interaction(message.from_user.id, message.from_user.username, message.text, "Рассылка выполнена")


@dp.message(Command("logs"))
async def handle_logs(message: Message):
    if message.from_user.username not in ADMINS:
        return
    if os.path.exists(LOG_FILE):
        await message.answer_document(FSInputFile(LOG_FILE))
    else:
        await message.answer("Логов пока нет.")


@dp.message(Command("faq"))
async def handle_faq(message: Message):
    FAQ = """
Привет, это ИИ бот, разработанный @VanYyOp!
Здесь вы можете испытать ИИ на деле, и посмотреть как он угадывает изображения!

ВАЖНО!
1. Сейчас бот работает ТОЛЬКО с изображениями 128x128
2. Отправлять картинки боту можно только картинкой, а НЕ файлом!
Команды:
- Для прочтения данного текста нажмите /faq
- Для связи с тех. поддержкой нажмите /tech
- Для активации бота нажмите /start

Вы можете выбрать одну из версий: старую или новую

- Старая версия только для изображений с числами 0-9999 на черном/белом фоне
- Новая версия для изображений с числами 0-99999 цветные!

После выбора версии вы можете генерировать и предсказывать цифры на изображениях!

Удачи ❤
    """
    await message.answer(FAQ)


@dp.message(Command("tech"))
async def handle_tech(message: Message):
    TECH = """
По вопросам:
1. По работе бота
2. По загрузке изображений
3. Сбоям
ТП: @VanYyOp 💖
    """
    await message.answer(TECH)


# === Запуск ===
async def main():
    print("Бот запущен...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())

