"""中文新闻文本预处理与语言学基础分析实验。"""

from collections import Counter
from pathlib import Path
import re

import jieba
import jieba.posseg as pseg


BASE_DIR = Path(__file__).resolve().parent
NEWS_FILE = BASE_DIR / "news.txt"
USER_DICT_FILE = BASE_DIR / "user_dict.txt"
STOPWORDS_FILE = BASE_DIR / "stopwords.txt"


def read_text(path: Path) -> str:
    """以 UTF-8 编码读取文本。"""
    return path.read_text(encoding="utf-8")


def clean_text(text: str) -> str:
    """去除空白和无关特殊符号，同时保留句子边界与引号。"""
    text = re.sub(r"\s+", "", text)
    # 保留中文、字母、数字和新闻中有意义的中英文标点。
    return re.sub(
        r"[^\u4e00-\u9fffA-Za-z0-9，。；：！？、“”‘’（）()《》,.!?%％—\-]",
        "",
        text,
    )


def is_content_token(token: str) -> bool:
    """判断词元是否含有中文、字母或数字，用于剔除纯标点。"""
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z0-9]", token))


def make_tokenizer(user_dict: Path | None = None) -> jieba.Tokenizer:
    """建立相互独立的分词器，保证前后实验互不污染。"""
    tokenizer = jieba.Tokenizer()
    tokenizer.initialize()
    if user_dict is not None:
        tokenizer.load_userdict(str(user_dict))
    return tokenizer


def segment(tokenizer: jieba.Tokenizer, text: str) -> list[str]:
    return [word.strip() for word in tokenizer.cut(text) if word.strip()]


def load_stopwords(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def print_word_list(title: str, words: list[str]) -> None:
    print(f"\n{title}")
    print(" / ".join(words))


def show_dictionary_comparison(
    tokenizer_before: jieba.Tokenizer, tokenizer_after: jieba.Tokenizer
) -> None:
    examples = [
        "长沙市智慧交通技术应用试点项目正式启动",
        "利用人工智能、大数据和自然语言处理等技术",
        "岳麓大道发生车辆拥堵",
        "长沙市交通运输局联合多家高校",
        "面向城市交通数据的智能分析系统",
    ]
    print("\n【任务3：自定义词典局部对比】")
    for example in examples:
        before = [w for w in segment(tokenizer_before, example) if is_content_token(w)]
        after = [w for w in segment(tokenizer_after, example) if is_content_token(w)]
        print(f"原句：{example}")
        print("词典前：" + " / ".join(before))
        print("词典后：" + " / ".join(after))


def print_frequency(words: list[str], top_n: int = 15) -> None:
    # 纯数字主要来自日期和时刻，对新闻主题词统计帮助较小，因此不计入榜单。
    frequency_words = [word for word in words if not word.isdigit()]
    counts = Counter(frequency_words)
    print(f"\n【任务5：词频最高的{top_n}个词】")
    print(f"{'排名':<6}{'词语':<16}{'出现次数'}")
    for rank, (word, count) in enumerate(counts.most_common(top_n), 1):
        print(f"{rank:<6}{word:<16}{count}")


def print_pos_tags(tokenizer: jieba.Tokenizer, text: str) -> None:
    """使用加载了自定义词典的分词器进行词性标注。"""
    postokenizer = pseg.POSTokenizer(tokenizer)
    tagged = [item for item in postokenizer.cut(text) if is_content_token(item.word)]
    print("\n【任务6：完整词性标注结果】")
    print(" / ".join(f"{item.word}/{item.flag}" for item in tagged))


def print_entities() -> None:
    """课堂未配置中文 NER 模型，因此采用人工识别、程序整理。"""
    entities = [
        ("李明", "PERSON", "项目负责人李明介绍，传统交通信息处理往往需要……"),
        ("长沙", "LOCATION", "人工智能技术助力智慧交通，长沙启动城市交通智能分析试点。"),
        ("长沙市", "LOCATION", "2026年9月12日，长沙市智慧交通技术应用试点项目正式启动。"),
        ("岳麓大道", "LOCATION", "9月12日上午，岳麓大道发生车辆拥堵……"),
        ("五一大道", "LOCATION", "五一大道、芙蓉路和湘江中路等道路……"),
        ("芙蓉路", "LOCATION", "五一大道、芙蓉路和湘江中路等道路……"),
        ("湘江中路", "LOCATION", "五一大道、芙蓉路和湘江中路等道路……"),
        ("岳麓山", "LOCATION", "周末有关岳麓山、橘子洲等景区……"),
        ("橘子洲", "LOCATION", "周末有关岳麓山、橘子洲等景区……"),
        ("长沙市交通运输局", "ORGANIZATION", "该项目由长沙市交通运输局联合多家高校……"),
        ("湖南工商大学人工智能研究团队", "ORGANIZATION", "湖南工商大学人工智能研究团队展示了一套……"),
        ("长沙交警", "ORGANIZATION", "长沙交警及时开展交通疏导。"),
        ("2026年9月12日", "TIME", "2026年9月12日，长沙市智慧交通技术应用试点项目正式启动。"),
        ("9月12日上午", "TIME", "9月12日上午，岳麓大道发生车辆拥堵……"),
        ("工作日上午7时30分至9时", "TIME", "系统发现工作日上午7时30分至9时……"),
        ("周末", "TIME", "而周末有关岳麓山、橘子洲等景区……"),
    ]
    print("\n【任务7：命名实体识别（人工识别 + 程序整理）】")
    print(f"{'实体':<22}{'实体类型':<16}所在句子")
    for entity, entity_type, sentence in entities:
        print(f"{entity:<22}{entity_type:<16}{sentence}")


def print_syntax_analysis() -> None:
    print("\n【任务8：句法基础分析】")
    print("句子：湖南工商大学人工智能研究团队展示了一套面向城市交通数据的智能分析系统。")
    print("谁？       → 湖南工商大学人工智能研究团队")
    print("做了什么？ → 展示")
    print("展示什么？ → 一套面向城市交通数据的智能分析系统")
    print("主语：湖南工商大学人工智能研究团队")
    print("谓语：展示")
    print("宾语：一套面向城市交通数据的智能分析系统")
    print("主要定语：‘湖南工商大学人工智能’修饰‘研究团队’；")
    print("          ‘一套’和‘面向城市交通数据的智能分析’修饰‘系统’。")


def main() -> None:
    raw_text = read_text(NEWS_FILE)
    cleaned_text = clean_text(raw_text)

    print("【任务1：原始文本】")
    print(raw_text)
    print("【任务1：清洗后文本】")
    print(cleaned_text)

    tokenizer_before = make_tokenizer()
    tokenizer_after = make_tokenizer(USER_DICT_FILE)

    words_before = segment(tokenizer_before, cleaned_text)
    words_after = segment(tokenizer_after, cleaned_text)
    print_word_list("【任务2/3：使用自定义词典前的完整分词结果】", words_before)
    print_word_list("【任务3：使用自定义词典后的完整分词结果】", words_after)
    show_dictionary_comparison(tokenizer_before, tokenizer_after)

    stopwords = load_stopwords(STOPWORDS_FILE)
    content_words = [word for word in words_after if is_content_token(word)]
    filtered_words = [word for word in content_words if word not in stopwords]
    print_word_list("【任务4：停用词过滤前（已剔除标点）】", content_words)
    print_word_list("【任务4：停用词过滤后】", filtered_words)
    print(
        f"过滤前共 {len(content_words)} 个词，过滤后共 {len(filtered_words)} 个词，"
        f"删除 {len(content_words) - len(filtered_words)} 个停用词。"
    )

    print_frequency(filtered_words)
    print_pos_tags(tokenizer_after, cleaned_text)
    print_entities()
    print_syntax_analysis()


if __name__ == "__main__":
    main()
