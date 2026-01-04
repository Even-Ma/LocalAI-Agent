from openai import OpenAI
import config

class LLMClassifier:
    def __init__(self):
        self.client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)

    def classify_paper(self, text_snippet, topics):
        """
        根据文本片段和给定的主题列表，对论文进行分类
        """
        topics_str = ", ".join(topics)
        prompt = f"""
        你是一个专业的学术文献管理员。
        请根据以下论文的摘要或开头内容，将其归类到以下类别之一：[{topics_str}]。
        
        规则：
        1. 只返回类别名称，不要包含任何标点符号或其他解释。
        2. 如果无法确定，返回列表中的第一个作为默认值。
        
        论文内容片段：
        {text_snippet[:1500]}...
        """

        try:
            response = self.client.chat.completions.create(
                model=config.MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            category = response.choices[0].message.content.strip()
            # 简单的清洗，防止模型啰嗦
            for topic in topics:
                if topic.lower() in category.lower():
                    return topic
            return topics[0] # Fallback
        except Exception as e:
            print(f"Warning: LLM classification failed ({e}), utilizing default topic.")
            return topics[0]