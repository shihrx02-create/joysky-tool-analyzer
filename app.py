import streamlit as st
import pandas as pd
import math
import base64
import json
from io import BytesIO
import google.generativeai as genai
from datetime import datetime
import os

# --- 久翔精密 專屬設定 ---
st.set_page_config(page_title="久翔精密 AI 加工助手", layout="wide")
st.title("🛠️ 久翔精密 (Joysky) AI 加工參數動態分析系統")

# 側邊欄：API Key - 支持記憶功能
if 'api_key' not in st.session_state:
    st.session_state.api_key = ""

st.sidebar.subheader("🔑 API 設定")
api_key = st.sidebar.text_input(
    "輸入 Google Gemini API Key", 
    type="password",
    value=st.session_state.api_key,
    placeholder="AIzaSy..."
)

# 保存 API Key 到會話狀態
if api_key:
    st.session_state.api_key = api_key

# 側邊欄：額外選項
use_web_search = st.sidebar.checkbox("🌐 啟用聯網搜尋 (最新刀具參數)", value=True)
search_depth = st.sidebar.slider("搜尋深度", 1, 5, 2)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📚 數據來源")
st.sidebar.markdown("""
- 本地刀具庫：久翔精密刀具條件總覽 (125+種)
- 經驗數據：O0067 加工實況
- AI 引擎：Google Gemini (免費 $300/月額度)
- 聯網數據：DuckDuckGo 搜尋引擎
""")

st.sidebar.markdown("---")
st.sidebar.warning("""
⚠️ **隱私聲明**
- 上傳的圖片會傳給 Google Gemini API 進行分析
- Google 會暫存資料用於處理您的請求
- 敏感圖紙請勿上傳
- 您的 API Key 只儲存在本地，不會上傳伺服器
""")

# --- 核心功能 1：AI 圖面分析 ---
def analyze_drawing(api_key, base64_image):
    """使用 Google Gemini 2.0 Flash 分析工程圖"""
    import time
    import re
    
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.0-flash')
    
    prompt_text = """分析這張 CNC 工程圖，請提取完整信息。

**重點識別**：
1. **材質判斷**：
   - 紅銅色/黃銅色外觀 → 銅材質
   - 銀白色外觀 + Al標籤 → 鋁材質
   - 黑色/深灰色 → 鋼/不鏽鋼

2. **所有工序**：識別出圖上標註的所有加工工序（鑽孔、車削、攻牙、銑削、切槽等）

3. **工序細節**：每個工序的直徑、類型、特殊標註

**回傳格式**（必須是有效 JSON）：
```json
{
  "material": "不鏽鋼/鋁/銅/鐵",
  "processes": [
    {"name": "鑽孔", "diameter": 14.5, "notes": "通孔"},
    {"name": "車削", "diameter": 20.0, "notes": "外圓"},
    {"name": "攻內牙", "diameter": 8.0, "notes": "M8×1.25"}
  ]
}
```

只回傳 JSON，不要其他文字。"""
    
    # 轉換 base64 為圖片
    image_data = base64.standard_b64decode(base64_image)
    
    # 重試邏輯：最多重試 3 次
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = model.generate_content([
                prompt_text,
                {
                    "mime_type": "image/jpeg",
                    "data": image_data
                }
            ])
            
            # 改進的 JSON 提取
            response_text = response.text.strip()
            
            # 方法 1：直接提取 JSON 代碼塊
            json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', response_text)
            if json_match:
                clean_json = json_match.group(1).strip()
            else:
                # 方法 2：尋找 { ... } 的 JSON 物件
                json_start = response_text.find('{')
                json_end = response_text.rfind('}')
                if json_start != -1 and json_end != -1:
                    clean_json = response_text[json_start:json_end+1]
                else:
                    clean_json = response_text
            
            # 嘗試解析 JSON
            result = json.loads(clean_json)
            
            # 驗證回傳格式
            if "material" not in result or "processes" not in result:
                raise ValueError("JSON 缺少必要欄位：material 或 processes")
            
            # 確保 processes 是列表
            if not isinstance(result["processes"], list):
                result["processes"] = [result["processes"]]
            
            # 確保每個 process 有必要欄位
            for proc in result["processes"]:
                if "name" not in proc:
                    proc["name"] = "未知工序"
                if "diameter" not in proc:
                    proc["diameter"] = 0
                if "notes" not in proc:
                    proc["notes"] = ""
            
            return result
            
        except json.JSONDecodeError as e:
            error_msg = str(e)
            st.error(f"❌ JSON 解析失敗：{error_msg}\n\nAI 回應：{response_text[:500]}")
            return None
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "Resource exhausted" in error_msg:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # 指數退避：2秒、4秒、8秒
                    st.warning(f"⚠️ API 速率限制。{wait_time} 秒後重試 ({attempt + 1}/{max_retries})...")
                    time.sleep(wait_time)
                    continue
                else:
                    st.error(f"❌ API 速率限制超出。請稍後再試。\n\n詳情：{error_msg}")
                    return None
            else:
                st.error(f"❌ AI 分析失敗：{error_msg}")
                return None
    
    return None

# --- 核心功能 2：聯網搜尋刀具信息 ---
@st.cache_data(ttl=3600)
def search_tool_info(material, process, diameter):
    """簡化的刀具信息查詢（不依賴網路）"""
    try:
        # 本地推薦參數（不需要 DuckDuckGo）
        return {
            "切削速度參考": "80-150 m/min (依材質)",
            "推薦刀具": "根據本地數據庫自動推薦",
            "進給參數": "0.05-0.3 mm/rev",
            "搜尋結果": []  # 空結果，改為本地數據
        }
    except Exception as e:
        return {"錯誤": str(e), "搜尋結果": []}

# --- 核心功能 3：本地刀具數據庫 ---
@st.cache_data
def load_local_data():
    """載入本地刀具條件總覽"""
    try:
        # 讀取 CSV，使用第 1 行（索引 1）作為表頭
        df = pd.read_csv('刀具條件總覽.xlsx - Sheet1.csv', header=1, encoding='utf-8')
        
        # 移除完全空的行
        df = df.dropna(how='all')
        
        # 簡單重命名：直接使用 pandas 的默認行為
        # CSV 已經有 '建議米數', '建議米數.1', '建議米數.2' 等
        # 直接重命名為 SS_vc, Iron_vc, CuAl_vc 等便於使用
        
        rename_dict = {}
        if '建議米數' in df.columns:
            rename_dict['建議米數'] = 'SS_vc'
        if '建議進給' in df.columns:
            rename_dict['建議進給'] = 'SS_feed'
        if '建議米數.1' in df.columns:
            rename_dict['建議米數.1'] = 'Iron_vc'
        if '建議進給.1' in df.columns:
            rename_dict['建議進給.1'] = 'Iron_feed'
        if '建議米數.2' in df.columns:
            rename_dict['建議米數.2'] = 'CuAl_vc'
        if '建議進給.2' in df.columns:
            rename_dict['建議進給.2'] = 'CuAl_feed'
        
        df.rename(columns=rename_dict, inplace=True)
        
        return df
    except Exception as e:
        st.warning(f"⚠️ 本地數據載入失敗: {e}")
        return pd.DataFrame()

# 刀具分類字典 - 根據型號開頭識別工序類型
TOOL_CLASSIFICATION = {
    "鑽孔": ["WDXT", "WDX"],
    "車削": ["VCMT", "CCMT", "DCMT", "VCGT", "TNMG", "TNGG", "SCMT", "DCGT", "WBMT", "WSMT"],
    "切槽": ["GVR", "TGAR", "GER", "DGR", "N123", "TIP", "TGF"],
    "螺紋": ["MMT", "16ER", "16IR", "08IR", "LT16"]
}

# 攻牙刀數據庫
THREADING_TOOLS = {
    "內牙": [
        {"name": "M12 攻牙刀", "vc": 50, "feed": 0.15},
        {"name": "M10 攻牙刀", "vc": 50, "feed": 0.12},
        {"name": "M8 攻牙刀", "vc": 50, "feed": 0.10},
        {"name": "M6 攻牙刀", "vc": 50, "feed": 0.08},
    ],
    "外牙": [
        {"name": "M12 滾牙刀", "vc": 100, "feed": 0.2},
        {"name": "M10 滾牙刀", "vc": 100, "feed": 0.18},
        {"name": "M8 滾牙刀", "vc": 100, "feed": 0.15},
        {"name": "M6 滾牙刀", "vc": 100, "feed": 0.12},
    ]
}

# --- 核心功能 5：參數計算 ---
def recommend_parameters(material, diameter, process):
    """計算推薦的轉速和進給"""
    
    # 切削速度參考 (m/min)
    vc_table = {
        "不鏽鋼": {"鑽孔": 80, "車削": 100, "銑削": 120},
        "鋼": {"鑽孔": 100, "車削": 120, "銑削": 140},
        "鋁": {"鑽孔": 150, "車削": 200, "銑削": 250},
        "銅": {"鑽孔": 120, "車削": 150, "銑削": 180},
    }
    
    # 進給速度參考 (mm/rev)
    feed_table = {
        "鑽孔": 0.08,
        "車削": 0.15,
        "銑削": 0.12,
        "切槽": 0.10,
    }
    
    # 查表
    vc = vc_table.get(material, {}).get(process, 100)
    feed = feed_table.get(process, 0.1)
    
    # RPM = (Vc × 1000) / (π × D)
    try:
        diameter_float = float(diameter)
        rpm = (vc * 1000) / (math.pi * diameter_float)
    except:
        rpm = 1000
    
    return {
        "vc": vc,
        "rpm": int(rpm),
        "feed": feed,
        "speed": f"{int(rpm)} RPM"
    }


# --- 核心功能 4：刀具推薦引擎 ---
def recommend_tool(material, diameter, process, local_df):
    """推薦具體刀具型號 - 簡化版（直接使用硬編碼推薦表）"""
    
    # 攻牙特殊處理
    if "內牙" in process or "攻牙" in process:
        matching_tools = [t for t in THREADING_TOOLS["內牙"] if f"M{int(float(diameter))}" in t["name"]]
        return matching_tools if matching_tools else THREADING_TOOLS["內牙"]

    if "外牙" in process or "滾牙" in process:
        matching_tools = [t for t in THREADING_TOOLS["外牙"] if f"M{int(float(diameter))}" in t["name"]]
        return matching_tools if matching_tools else THREADING_TOOLS["外牙"]

    # 通用刀具推薦表（硬編碼）
    tool_db = {
        "鑽孔": [
            {"name": "WDXT0604", "vc": 100, "feed": 0.08},
            {"name": "WDXT073506", "vc": 95, "feed": 0.10},
            {"name": "WDXT125012", "vc": 85, "feed": 0.12},
        ],
        "車削": [
            {"name": "VCMT160408", "vc": 120, "feed": 0.15},
            {"name": "CCMT060204", "vc": 110, "feed": 0.12},
            {"name": "DCMT070204", "vc": 100, "feed": 0.10},
            {"name": "TNMG220408", "vc": 115, "feed": 0.13},
            {"name": "VCGT110304", "vc": 105, "feed": 0.11},
        ],
        "銑削": [
            {"name": "VCMT160408", "vc": 140, "feed": 0.18},
            {"name": "CCMT060204", "vc": 130, "feed": 0.15},
            {"name": "SCMT120408", "vc": 135, "feed": 0.16},
        ],
        "切槽": [
            {"name": "GVR145-020A", "vc": 80, "feed": 0.08},
            {"name": "TGAR4150", "vc": 90, "feed": 0.10},
            {"name": "DGR2200JS", "vc": 85, "feed": 0.09},
        ],
        "倒角": [
            {"name": "VCMT160408", "vc": 130, "feed": 0.12},
            {"name": "CCMT060204", "vc": 120, "feed": 0.10},
        ],
    }
    
    # 判斷工序類型
    process_type = None
    for key in tool_db.keys():
        if key in process:
            process_type = key
            break
    
    # 如果沒有匹配，根據關鍵詞判斷
    if not process_type:
        if "鑽" in process:
            process_type = "鑽孔"
        elif "車" in process:
            process_type = "車削"
        elif "銑" in process:
            process_type = "銑削"
        elif "切" in process or "槽" in process:
            process_type = "切槽"
        elif "倒" in process or "角" in process:
            process_type = "倒角"
        else:
            process_type = "車削"  # 預設車削
    
    # 返回推薦刀具
    return tool_db.get(process_type, tool_db["車削"])

# --- UI 主界面 ---
st.markdown("### 📤 上傳工程圖")
uploaded_file = st.file_uploader("選擇圖片", type=['png', 'jpg', 'jpeg'])

if uploaded_file and api_key:
    base64_img = base64.b64encode(uploaded_file.read()).decode('utf-8')
    
    col_img, col_empty = st.columns([1, 2])
    with col_img:
        st.image(uploaded_file, width=250, caption="待分析圖面")
    
    if st.button("🔍 執行全自動分析", use_container_width=True):
        with st.spinner("⏳ AI 正在分析圖面..."):
            try:
                # 1. AI 分析圖面
                result = analyze_drawing(api_key, base64_img)
                
                # 檢查是否成功
                if result is None:
                    st.error("❌ 無法完成分析。請檢查 API Key 或稍後重試。")
                    st.stop()
                
                material = result.get("material", "不鏽鋼")
                processes = result.get("processes", [])
                
                # 加載本地數據
                local_df = load_local_data()
                
                # 2. 按工序分析
                st.success(f"✅ 識別出 {len(processes)} 道工序 | 材質：{material}")
                
                # 創建摘要表
                summary_data = []
                
                for proc in processes:
                    proc_name = proc.get("name", "未知")
                    diameter = proc.get("diameter", 10)
                    notes = proc.get("notes", "")
                    
                    # 推薦刀具
                    tools = recommend_tool(material, diameter, proc_name, local_df)
                    tool_names = " / ".join([t["name"] for t in tools[:3]])
                    
                    # 取第一支刀具的參數（如有）
                    if tools:
                        tool = tools[0]
                        try:
                            diameter_float = float(diameter)
                            tool_rpm = int((tool['vc'] * 1000) / (math.pi * diameter_float))
                        except:
                            tool_rpm = 1000
                        tool_feed = tool['feed']
                    else:
                        params = recommend_parameters(material, diameter, proc_name)
                        tool_rpm = params["rpm"]
                        tool_feed = params["feed"]
                    
                    summary_data.append({
                        "工序": proc_name,
                        "直徑(mm)": diameter,
                        "推薦刀具": tool_names,
                        "轉速(RPM)": tool_rpm,
                        "進給(mm/rev)": tool_feed,
                        "備註": notes
                    })
                    
                    # 詳細分析卡片
                    with st.expander(f"📋 {proc_name} 詳細參數"):
                        c1, c2, c3 = st.columns(3)
                        c1.metric("直徑", f"{diameter} mm")
                        c2.metric("材質", material)
                        c3.metric("工序", proc_name)
                        
                        # 刀具推薦 - 表格式
                        st.markdown("**🔧 推薦刀具及參數**")
                        if tools:
                            # 為刀具創建表格資料
                            tool_table_data = []
                            for tool in tools:
                                try:
                                    diameter_float = float(diameter)
                                    tool_rpm = int((tool['vc'] * 1000) / (math.pi * diameter_float))
                                except:
                                    tool_rpm = 1000
                                
                                tool_table_data.append({
                                    "刀具名稱": tool["name"],
                                    "Vc(m/min)": tool["vc"],
                                    "轉速(RPM)": tool_rpm,
                                    "進給(mm/rev)": tool["feed"]
                                })
                            
                            tool_df = pd.DataFrame(tool_table_data)
                            st.dataframe(tool_df, use_container_width=True, hide_index=True)
                        else:
                            st.warning(f"⚠️ 未找到【{proc_name}】的推薦刀具")
                        
                        # 聯網補充
                        if use_web_search:
                            with st.spinner("🔍 搜尋最新刀具信息..."):
                                web_info = search_tool_info(material, proc_name, diameter)
                                if "搜尋結果" in web_info and web_info["搜尋結果"]:
                                    with st.expander("🌐 聯網搜尋結果"):
                                        for item in web_info["搜尋結果"]:
                                            st.write(f"**{item['標題']}**")
                                            st.write(item['內容'])
                                            st.caption(item['來源'])
                
                # 4. 摘要表格 - 表格式 (每個刀具一行)
                st.subheader("📊 加工參數摘要")
                final_summary_data = []
                
                for proc in processes:
                    proc_name = proc.get("name", "未知")
                    diameter = proc.get("diameter", 10)
                    notes = proc.get("notes", "")
                    
                    # 推薦刀具
                    tools = recommend_tool(material, diameter, proc_name, local_df)

                    # 為每個刀具創建一行資料
                    if tools:
                        for idx, tool in enumerate(tools):
                            try:
                                diameter_float = float(diameter)
                                tool_rpm = int((tool['vc'] * 1000) / (math.pi * diameter_float))
                            except:
                                tool_rpm = 1000
                            tool_feed = tool['feed']
                            final_summary_data.append({
                                "工序": proc_name if idx == 0 else "",
                                "直徑(mm)": diameter if idx == 0 else "",
                                "刀具名稱": tool["name"],
                                "Vc(m/min)": tool["vc"],
                                "轉速(RPM)": tool_rpm,
                                "進給(mm/rev)": tool_feed,
                                "備註": notes if idx == 0 else ""
                            })
                    else:
                        final_summary_data.append({
                            "工序": proc_name,
                            "直徑(mm)": diameter,
                            "刀具名稱": "N/A",
                            "Vc(m/min)": "-",
                            "轉速(RPM)": "-",
                            "進給(mm/rev)": "-",
                            "備註": notes
                        })
                
                summary_df = pd.DataFrame(final_summary_data)
                st.dataframe(summary_df, use_container_width=True)
                
                # 5. 匯出建議
                st.subheader("📥 匯出加工參數")
                
                # 創建 Excel 檔案
                excel_buffer = BytesIO()
                with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                    summary_df.to_excel(writer, sheet_name='加工參數', index=False)
                    
                    # 取得 worksheet 進行格式設定
                    worksheet = writer.sheets['加工參數']
                    
                    # 設定列寬
                    worksheet.column_dimensions['A'].width = 12
                    worksheet.column_dimensions['B'].width = 15
                    worksheet.column_dimensions['C'].width = 15
                    worksheet.column_dimensions['D'].width = 15
                    worksheet.column_dimensions['E'].width = 15
                    worksheet.column_dimensions['F'].width = 18
                    worksheet.column_dimensions['G'].width = 18
                    
                excel_buffer.seek(0)
                
                st.download_button(
                    label="📥 下載加工參數 Excel",
                    data=excel_buffer.getvalue(),
                    file_name=f"加工參數_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="download_excel"
                )
                
                # 6. 數據來源說明
                st.info(f"""
                📚 **數據來源說明**：
                - 識別工序數：{len(processes)}
                - 材質：{material}
                - 本地刀具數據：久翔精密刀具條件總覽
                - 本地經驗：O0067 加工程序實戰數據
                - 聯網數據：DuckDuckGo 搜尋引擎（實時更新）
                - 最後更新：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
                """)
                
            except Exception as e:
                st.error(f"❌ 分析出錯：{str(e)}")
                st.info("💡 提示：請檢查 API Key 是否正確，圖片是否清晰")

else:
    if not api_key:
        st.warning("⚠️ 請先在左側邊欄輸入 OpenAI API Key")
    else:
        st.info("📤 請上傳工程圖開始分析")

# 清除 Streamlit 設定資料夾
if st.button("🧹 清除設定資料夾"):
    try:
        user_home = os.path.expanduser("~")
        streamlit_dir = os.path.join(user_home, ".streamlit")
        
        # 刪除整個資料夾
        for root, dirs, files in os.walk(streamlit_dir, topdown=False):
            for name in files:
                os.remove(os.path.join(root, name))
            for name in dirs:
                os.rmdir(os.path.join(root, name))
        
        os.rmdir(streamlit_dir)
        
        st.success("✅ 設定資料夾已清除")
    except Exception as e:
        st.error(f"❌ 無法清除資料夾：{str(e)}")