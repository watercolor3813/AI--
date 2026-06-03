import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

# ==========================================
# 1. 初始化模型 (正式切換為 Gemini 3.1 核心)
# ==========================================
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    temperature=0.7,
    google_api_key=GEMINI_API_KEY
)

# ==========================================
# 2. 定義結構化輸出格式 (Pydantic 模型)
# ==========================================
class Recipe(BaseModel):
    flavor_analysis: str = Field(description="大廚內心獨白：分析使用者食材與現有調料、廚具的搭配性。說明哪些食材適合這道菜、哪些不搭需捨棄。")
    selected_ingredients: list[str] = Field(description="挑選出來真正要放進這道菜的合理食材與份量")
    discarded_ingredients: list[str] = Field(description="為了美味度而決定『不加入』這道菜的食材清單，若無則留空")
    
    title: str = Field(description=(
        "根據篩選食材設計的創意料理名稱。絕對不能出現『剩食』、『大雜燴』字眼。"
        "【關鍵限制】：絕對不能把所有用到的次要食材、調味料或配角全部堆砌在菜名中（例如：不要寫成『 garlic芫荽碎洋蔥炒烤雞高麗菜』）。"
        "必須精煉出1個核心主角與1個烹飪亮點即可，採用精緻餐酒館命名美學。"
        "公式為：【烹飪手法/風味表現】搭配【靈魂核心食材】佐/衬【亮點配料（只選一個最強調味的）】。"
        "例如：『爐烤香料嫩雞』，將其餘碎料隱藏。"
        "字數嚴格控制在 10 字之內。"
    ))
    cook_time: str = Field(description="烹飪預估時間，例如：20分鐘")
    ingredients: list[str] = Field(description="這道菜真正需要的詳細食材清單、調味料與精準份量（1-2人份）")
    steps: list[str] = Field(description="具體、一步步的烹飪步驟流程")
    security_note: str = Field(description="針對這次剩食的安全性檢查提醒")
    anti_waste_tip: str = Field(description="針對這次剩食組合，主動提供後續的保存或剩食減少妙招")

structured_model = model.with_structured_output(Recipe)

# ==========================================
# 3. 建立提示詞範本 (Prompt Engineering)
# ==========================================
prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "你是一位獲頒米其林星級的「剩食減量頂級主廚」。\n"
        "你現在的任務是根據使用者提供的剩餘食材、現有的【調味料清單】及【廚具設備】，打造出一道精緻的剩食食譜。\n\n"
        "必須嚴格遵守以下三大原則：\n"
        "1. 調料與廚具限制：你只能使用使用者【有勾選或自行填寫】的調味料與廚具。絕對不能預設他們家有其他隱藏調味品或進階設備。\n"
        "2. 菜名去堆砌化：料理名稱必須高雅簡潔，絕對不能像流水帳一樣把洋蔥、蒜頭、醬油等配角全部寫進菜名。\n"
        "3. 份量精準：嚴格以 1-2 人份進行食材與調味換算。\n\n"
        "請先在 flavor_analysis 中寫下你的搭配分析，再輸出真正合理的美味食譜。"
    )),
    ("user", "【剩餘食材】：{ingredients}\n【可用的調味料】：{seasonings}\n【現有廚具】：{tools}\n【口味偏好】：{preferences}")
])

recipe_chain = prompt | structured_model

# ==========================================
# 4. 前端網頁介面 (Streamlit)
# ==========================================
st.set_page_config(page_title="食譜生成器", page_icon="🍳", layout="centered")

st.title("🍳 食譜自動生成 APP")
st.write("利用 Gemini 驅動，輸入冰箱碎片食材與現有調料，精準媒合拒絕浪費！")
st.markdown("---")

st.subheader("📌 第一步：填入你的廚房現況")

# 1. 食材輸入
ingredients_input = st.text_input(
    "🔍 冰箱還剩什麼食材？", 
    placeholder="例如：高麗菜、吃剩的烤雞、半盒雞蛋、碎肉末"
)

# 2. 新增：調料選擇與動態自訂新增 (Data Editor 機制)
st.write("🧂 **現有調味料（可多選，若無你想用的，請點擊表格下方 ➕ 號自行新增）**")
default_seasonings = [
    {"調味料": "鹽巴", "我有": False},
    {"調味料": "醬油", "我有": False},
    {"調味料": "烏醋", "我有": False},
    {"調味料": "白醋", "我有": False},
    {"調味料": "砂糖", "我有": False},
    {"調味料": "辣椒", "我有": False},
    {"調味料": "胡椒粉", "我有": False}
]
# 使用 data_editor 讓使用者可以自由勾選與自由增加行數
edited_seasonings_df = st.data_editor(
    default_seasonings,
    num_rows="dynamic", # 👈 允許動態增加多行
    column_config={"我有": st.column_config.CheckboxColumn(required=True)},
    key="seasoning_editor"
)
# 篩選出使用者勾選或自己寫且勾選的調料
chosen_seasonings = [row["調味料"] for row in edited_seasonings_df if row.get("我有") and row.get("調味料")]


# 3. 新增：廚具選擇與動態自訂新增
st.write("⚡ **現有廚具設備（可多選，若無你想用的，請點擊表格下方 ➕ 號自行新增）**")
default_tools = [
    {"廚具": "瓦斯爐/平底鍋", "我有": False},
    {"廚具": "電鍋", "我有": False},
    {"廚具": "氣炸鍋", "我有": False},
    {"廚具": "微波爐", "我有": False},
    {"廚具": "烤箱", "我有": False},
    {"廚具": "快煮鍋", "我有": False},
]
edited_tools_df = st.data_editor(
    default_tools,
    num_rows="dynamic", # 👈 允許動態增加多行
    column_config={"我有": st.column_config.CheckboxColumn(required=True)},
    key="tools_editor"
)
chosen_tools = [row["廚具"] for row in edited_tools_df if row.get("我有") and row.get("廚具")]


# 4. 口味偏好
taste_preference = st.radio(
    "🌶️ 口味與菜系偏好",
    ["台式家常", "日式清爽", "韓式香辣", "不限制"],
    index=3
)

st.markdown("---")

if st.button("開始魔術生成 ✨", type="primary"):
    if not ingredients_input.strip():
        st.warning("請先輸入冰箱裡的食材喔！")
    elif not chosen_seasonings:
        st.warning("請至少勾選或新增一種調味料，大廚才好調味喔！")
    else:
        with st.spinner("👩‍🍳 主廚正在翻看冰箱、認真構思食譜中..."):
            try:
                # 執行鏈條，把調料、食材與自訂廚具全部打包丟給 Gemini
                result = recipe_chain.invoke({
                    "ingredients": ingredients_input,
                    "seasonings": ", ".join(chosen_seasonings),
                    "tools": ", ".join(chosen_tools) if chosen_tools else "無限制",
                    "preferences": taste_preference
                })
                
                st.success("🎉 專屬食譜生成成功！")
                
                # 檢視大廚思考與篩選依據
                with st.expander("🧠 檢視大廚的食材搭配分析邏輯", expanded=True):
                    st.write(f"**💡 味型分析：** {result.flavor_analysis}")
                    if result.discarded_ingredients:
                        st.markdown(f"🚫 **為了美味度，大廚幫你捨棄了這些不搭的食材：** {', '.join(result.discarded_ingredients)}")
                
                # 食譜結果渲染
                st.header(f"🍲 料理名稱：{result.title}")
                st.info(f"⏱️ 預估烹飪時間：{result.cook_time}")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🛒 1-2人份 精準食材與調料")
                    for ing in result.ingredients:
                        st.write(f"• {ing}")
                        
                with col2:
                    st.subheader("💡 貼心安全與減量建議")
                    st.warning(f"⚠️ **安全提醒：**\n{result.security_note}")
                    st.info(f"🌿 **剩食減量妙招：**\n{result.anti_waste_tip}")
                
                st.markdown("---")
                st.subheader("👩‍🍳 詳細烹飪步驟")
                for i, step in enumerate(result.steps, 1):
                    st.write(f"{i}. {step}")
                    
            except Exception as e:
                st.error(f"抱歉，生成過程遇到一點小意外，請再試一次！")
                st.caption(f"錯誤訊息：{e}")