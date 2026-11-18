import csv
import json
import re
import unicodedata
from pathlib import Path
# Adapter này là tạm thời, có thể phải chỉnh lại để có thể chạy trên colab
# File CSV từ bước lấy mẫu
INPUT_FILE = "C:/Users/hminh/Desktop/NLP-BTL/W02/zhang_200_sample_seed42.csv"

# File JSON đầu ra cho Dr.ECI Explorer
OUTPUT_FILE = "C:/Users/hminh/Desktop/NLP-BTL/W02/eventstoryline_200.json"

# Tiền tố cần loại bỏ khỏi Source sentence
PREFIX = "causal </s></s> unrelated </s></s>"

# Tokenizer
TOKEN_PATTERN = re.compile(
    r"</s>|[\w]+(?:['’][\w]+)*|[^\w\s]",
    re.UNICODE
)


def tokenize(text):
    """Tách câu thành danh sách token."""
    return TOKEN_PATTERN.findall(text)


def normalize(token):
    """Chuẩn hóa token để so khớp."""
    return (
        unicodedata.normalize("NFKC", token)
        .casefold()
        .replace("’", "'")
    )


def clean_sentence(text):
    """Loại bỏ tiền tố đặc biệt nếu xuất hiện ở đầu câu."""
    text = str(text).strip()

    if text.startswith(PREFIX):
        text = text[len(PREFIX):].strip()

    return text



import unicodedata

def normalize_token(token):
    return (
        unicodedata.normalize("NFKC", token)
        .casefold()
        .strip()
    )


def find_event_position(words, event):
    event_tokens = [
        normalize_token(token)
        for token in event.split()
    ]

    sentence_tokens = [
        normalize_token(token)
        for token in words
    ]

    matched_positions = []
    event_idx = 0

    while event_idx < len(event_tokens):
        best_match = None
        best_length = 0

        # Duyệt tăng dần độ dài cụm: 1, 2, 3, ...
        for length in range(1, len(event_tokens) - event_idx + 1):
            phrase = event_tokens[event_idx:event_idx + length]

            # Tìm cụm trong câu
            candidates = []

            for i in range(len(sentence_tokens) - length + 1):
                if sentence_tokens[i:i + length] == phrase:
                    # Không dùng lại vị trí đã khớp
                    if all(
                        pos not in matched_positions
                        for pos in range(i, i + length)
                    ):
                        candidates.append(list(range(i, i + length)))

            if candidates:
                best_match = candidates[0]
                best_length = length
            else:
                # Không mở rộng được nữa
                break

        if best_match is None:
            raise ValueError(
                f"Không tìm thấy event '{event_tokens[event_idx]}' "
                f"trong câu."
            )

        matched_positions.extend(best_match)
        event_idx += best_length

    return sorted(matched_positions)



def convert_row(row):
    # Đọc và tiền xử lý câu
    sentence = clean_sentence(row["Source sentence"])

    # Token hóa
    words = tokenize(sentence)

    # Xác định vị trí hai event
    event1_position = find_event_position(
        words,
        row["event1"]
    )

    event2_position = find_event_position(
        words,
        row["event2"]
    )

    # Ánh xạ nhãn
    label = row["label"].strip().lower()

    if label == "cause-effect":
        bi_causal_label = 1
    elif label == "none":
        bi_causal_label = 0
    else:
        raise ValueError(f"Nhãn không hợp lệ: {label}")

    # Tạo cấu trúc dữ liệu Dr.ECI Explorer
    item = {
        "events_id": [
            f"{row['source_row_id']}_event1",
            f"{row['source_row_id']}_event2"
        ],

        "words": words,

        "tri_causal_label": None,

        "bi_causal_label": bi_causal_label,

        "events": [
            event1_position,
            event2_position
        ],

        "sample": {
            "sample_id": row["sample_id"],
            "source_row_id": row["source_row_id"],
            "type": row["type"],
            "event1": row["event1"],
            "event2": row["event2"],
            "answer_sentence": row["Answer sentence"]
        },

        "mediator_both": [],

        "addcon_ans": []
    }

    return item


def main():
    converted_data = []

    # Đọc CSV
    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for line_number, row in enumerate(reader, start=2):
            try:
                item = convert_row(row)
                converted_data.append(item)

            except Exception as error:
                raise ValueError(
                    f"Lỗi tại dòng CSV {line_number}: {error}"
                )

    # Ghi JSONL
    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        for item in converted_data:
            f.write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )

    # Thống kê
    print("Chuyển đổi hoàn tất!")
    print("Tổng số mẫu:", len(converted_data))
    print("JSONL output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()