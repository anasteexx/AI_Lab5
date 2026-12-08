from pathlib import Path

import chromadb
import streamlit as st
from openai import OpenAI


# Шляхи до папок і файлів проєкту
PROJECT_DIR = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_DIR / "docs"
VECTOR_DB_DIR = PROJECT_DIR / "vector_db"
RESULTS_FILE = PROJECT_DIR / "rez.md"

# Моделі OpenAI
CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"

# Назва колекції у векторному сховищі
COLLECTION_NAME = "ai_education_documents"


st.set_page_config(
    page_title="RAG — ШІ в освіті",
    page_icon="📚",
    layout="wide",
)

st.title("RAG-система: ШІ в освіті")
st.write(
    "Система шукає інформацію у власних документах і формує відповідь "
    "на основі знайдених фрагментів."
)


def get_openai_client():
    """Створює клієнт OpenAI, який читає ключ зі змінної середовища."""
    return OpenAI()


def split_into_chunks(text, chunk_size=180, overlap=30):
    """Розділяє текст на фрагменти зі збереженням невеликого перетину."""
    words = text.split()
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]

        if chunk_words:
            chunks.append(" ".join(chunk_words))

    return chunks


def get_chroma_client():
    """Відкриває локальне векторне сховище Chroma."""
    return chromadb.PersistentClient(path=str(VECTOR_DB_DIR))


def build_vector_store():
    """Читає документи, створює embeddings і зберігає їх у Chroma."""
    document_files = sorted(DOCS_DIR.glob("*.txt"))

    if len(document_files) < 3:
        raise ValueError(
            "У папці docs має бути щонайменше 3 текстові файли .txt."
        )

    chunks = []
    metadata = []
    ids = []

    for document_path in document_files:
        text = document_path.read_text(encoding="utf-8").strip()

        if not text:
            continue

        document_chunks = split_into_chunks(text)

        for chunk_number, chunk in enumerate(document_chunks, start=1):
            chunks.append(chunk)
            metadata.append(
                {
                    "source": document_path.name,
                    "chunk": chunk_number,
                }
            )
            ids.append(f"{document_path.stem}_{chunk_number}")

    if not chunks:
        raise ValueError("У документах не знайдено тексту для обробки.")

    client = get_openai_client()

    embedding_response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=chunks,
    )

    embeddings = [item.embedding for item in embedding_response.data]

    database = get_chroma_client()

    existing_collections = {
        collection.name for collection in database.list_collections()
    }

    if COLLECTION_NAME in existing_collections:
        database.delete_collection(COLLECTION_NAME)

    collection = database.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadata,
    )

    return len(document_files), len(chunks)


def get_collection():
    """Повертає створену колекцію або повідомляє, що індекс ще не створений."""
    database = get_chroma_client()

    collection_names = {
        collection.name for collection in database.list_collections()
    }

    if COLLECTION_NAME not in collection_names:
        return None

    return database.get_collection(COLLECTION_NAME)


def find_relevant_chunks(question, top_k=3):
    """Шукає найбільш релевантні фрагменти за embedding запитання."""
    collection = get_collection()

    if collection is None or collection.count() == 0:
        raise ValueError(
            "Спочатку натисни кнопку «Створити або оновити індекс»."
        )

    client = get_openai_client()

    question_embedding = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question,
    ).data[0].embedding

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    found_chunks = []

    for index, text in enumerate(results["documents"][0]):
        found_chunks.append(
            {
                "text": text,
                "source": results["metadatas"][0][index]["source"],
                "chunk": results["metadatas"][0][index]["chunk"],
                "distance": results["distances"][0][index],
            }
        )

    return found_chunks


def generate_rag_answer(question, found_chunks):
    """Передає знайдені фрагменти мовній моделі як контекст."""
    context_parts = []

    for item in found_chunks:
        context_parts.append(
            f"[Джерело: {item['source']}, фрагмент {item['chunk']}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(context_parts)

    client = get_openai_client()

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "Відповідай українською мовою, спираючись лише на "
                    "наданий контекст. Не додавай фактів із власних знань. "
                    "Якщо контекст не містить відповіді, прямо скажи: "
                    "«У наданих документах немає інформації, щоб відповісти "
                    "на це запитання». За можливості вкажи назву джерела."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Контекст:\n{context}\n\n"
                    f"Запитання користувача:\n{question}"
                ),
            },
        ],
    )

    return response.choices[0].message.content


def generate_answer_without_rag(question):
    """Формує відповідь тієї самої моделі без документів RAG."""
    client = get_openai_client()

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "user",
                "content": question,
            }
        ],
    )

    return response.choices[0].message.content


def save_result(question, found_chunks, rag_answer, plain_answer=None):
    """Додає запит, знайдені джерела й відповіді до файлу rez.md."""
    if not RESULTS_FILE.exists():
        RESULTS_FILE.write_text(
            "# Результати перевірки RAG-системи\n\n",
            encoding="utf-8",
        )

    with RESULTS_FILE.open("a", encoding="utf-8") as file:
        file.write(f"## Запит: {question}\n\n")

        file.write("### Знайдені фрагменти\n\n")
        for item in found_chunks:
            file.write(
                f"- Джерело: `{item['source']}`, "
                f"фрагмент {item['chunk']}, "
                f"відстань: {item['distance']:.4f}\n"
            )
            file.write(f"  > {item['text']}\n\n")

        file.write(f"### Відповідь RAG\n\n{rag_answer}\n\n")

        if plain_answer is not None:
            file.write(
                f"### Відповідь без RAG\n\n{plain_answer}\n\n"
            )

        file.write("---\n\n")


# Бічна панель: документи та створення індексу
with st.sidebar:
    st.header("Документи")

    if not DOCS_DIR.exists():
        DOCS_DIR.mkdir(parents=True)

    document_files = sorted(DOCS_DIR.glob("*.txt"))

    if document_files:
        for document in document_files:
            st.write(f"📄 {document.name}")
    else:
        st.warning("У папці docs поки немає TXT-документів.")

    st.caption(
        "Після додавання або зміни документів потрібно оновити індекс."
    )

    if st.button("Створити або оновити індекс", type="primary"):
        try:
            with st.spinner("Читаю документи та створюю embeddings..."):
                document_count, chunk_count = build_vector_store()

            st.success(
                f"Індекс створено. Документів: {document_count}; "
                f"фрагментів: {chunk_count}."
            )
        except Exception as error:
            st.error(f"Не вдалося створити індекс: {error}")

    collection = get_collection()

    if collection is not None:
        st.info(f"У векторному сховищі фрагментів: {collection.count()}")


# Приклади запитів для перевірки
st.subheader("Перевірка системи")

st.write(
    "Виконай щонайменше п’ять різних запитів за документами. "
    "Один запит має стосуватися інформації, якої в документах немає."
)

st.caption(
    "Приклади: «Як студент може використовувати ШІ для навчання?»; "
    "«Які дані не варто вводити в онлайн-сервіс ШІ?»; "
    "«Чому відповіді мовної моделі треба перевіряти?»; "
    "«Як ШІ може допомогти викладачу?»; "
    "«Який максимальний розмір файлу в Moodle ЧНУ?»"
)

question = st.text_input("Введи запитання:")
top_k = st.slider(
    "Кількість фрагментів для пошуку",
    min_value=1,
    max_value=5,
    value=3,
)

col1, col2 = st.columns(2)

with col1:
    ask_button = st.button("Отримати відповідь RAG", type="primary")

with col2:
    compare_button = st.button("Порівняти з відповіддю без RAG")


if ask_button or compare_button:
    if not question.strip():
        st.warning("Спочатку введи запитання.")
    else:
        try:
            with st.spinner("Шукаю фрагменти та формую відповідь..."):
                retrieved_chunks = find_relevant_chunks(question, top_k)
                rag_answer = generate_rag_answer(question, retrieved_chunks)

                plain_answer = None
                if compare_button:
                    plain_answer = generate_answer_without_rag(question)

            st.subheader("Знайдені фрагменти")

            for item in retrieved_chunks:
                with st.expander(
                    f"{item['source']} — фрагмент {item['chunk']}"
                ):
                    st.write(item["text"])
                    st.caption(
                        f"Відстань cosine: {item['distance']:.4f} "
                        "(менше значення означає ближчий вектор)"
                    )

            st.subheader("Відповідь із RAG")
            st.write(rag_answer)

            if plain_answer is not None:
                st.subheader("Відповідь без RAG")
                st.write(plain_answer)

                st.info(
                    "Порівняй точність, повноту та відповідність відповіді "
                    "наданим документам."
                )

            save_result(
                question,
                retrieved_chunks,
                rag_answer,
                plain_answer,
            )
            st.success("Результат додано до файлу rez.md.")

        except Exception as error:
            st.error(f"Під час виконання запиту сталася помилка: {error}")


# Завантаження файлу з результатами для звіту
if RESULTS_FILE.exists():
    st.divider()
    st.download_button(
        label="Завантажити результати перевірки (rez.md)",
        data=RESULTS_FILE.read_text(encoding="utf-8"),
        file_name="rez.md",
        mime="text/markdown",
    )