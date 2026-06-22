# app.py
# 运行方式：在终端执行 streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import os
import traceback

# ==================== 页面配置 ====================
st.set_page_config(page_title="IT岗位城市宜居度推荐系统", layout="wide")
st.title("💻 IT从业者城市宜居度推荐系统")
st.markdown("基于薪资、生活成本、技能匹配的个性化城市选择工具")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==================== 数据加载 ====================
@st.cache_data
def load_data():
    """加载所有数据并构建城市特征"""
    try:
        # 加载岗位数据
        job_path = os.path.join(BASE_DIR, "job_data_cleaned.csv")
        job_df = pd.read_csv(job_path)

        # 加载消费数据
        cost_path = os.path.join(BASE_DIR, "生活消费水平表.csv")
        cost_df = pd.read_csv(cost_path)
        if '城市' in cost_df.columns:
            cost_df = cost_df.rename(columns={'城市': 'city'})

        # 转换数值列类型
        cost_df['每月单人预计费用/元'] = pd.to_numeric(cost_df['每月单人预计费用/元'], errors='coerce')
        cost_df['租赁住宅元/㎡'] = pd.to_numeric(cost_df['租赁住宅元/㎡'], errors='coerce')

        job_df['city'] = job_df['city'].str.strip()
        cost_df['city'] = cost_df['city'].str.strip()

        job_df = job_df[job_df['city'] != '其他'].copy()

        valid_cities = set(cost_df['city'].unique())
        job_df = job_df[job_df['city'].isin(valid_cities)].copy()

        if len(job_df) == 0:
            st.error("❌ 没有找到匹配的城市数据！")
            return None, None, None

        # ===== 使用预处理数据中的字段 =====
        # 聚合城市岗位特征（使用已有的归一化字段）
        city_agg = job_df.groupby('city').agg({
            'salary_avg': 'mean',  # 原始薪资（用于显示）
            'salary_score': 'mean',  # ✅ 已归一化
            'edu_score': 'mean',  # ✅ 已归一化
            'exp_score': 'mean',  # ✅ 已归一化
            'skill_score': 'mean',  # ✅ 已归一化
            'job_attractiveness_score': 'mean'  # ✅ 已归一化
        }).reset_index()

        # 合并消费数据
        city_df = pd.merge(city_agg, cost_df, on='city', how='inner')

        if len(city_df) == 0:
            st.error("❌ 合并数据后没有城市！")
            return None, None, None

        # 确保数值类型
        city_df['每月单人预计费用/元'] = pd.to_numeric(city_df['每月单人预计费用/元'], errors='coerce')
        city_df['租赁住宅元/㎡'] = pd.to_numeric(city_df['租赁住宅元/㎡'], errors='coerce')

        city_df = city_df.fillna(0)

        # 计算衍生特征（消费数据需要自己归一化）
        scaler_mm = MinMaxScaler()

        # 消费数据归一化（越低越好，取反）
        cost_norm = 1 - scaler_mm.fit_transform(city_df[['每月单人预计费用/元']])
        rent_norm = 1 - scaler_mm.fit_transform(city_df[['租赁住宅元/㎡']])

        city_df['cost_norm'] = cost_norm.flatten()
        city_df['rent_norm'] = rent_norm.flatten()

        # 计算成本收入比
        city_df['cost_income_ratio'] = city_df['每月单人预计费用/元'] / city_df['salary_avg']

        # ===== 计算综合宜居度（使用预处理字段 + 消费数据归一化） =====
        city_df['livability_score'] = (
                city_df['salary_score'] * 0.30 +  # 薪资（已归一化）
                city_df['cost_norm'] * 0.20 +  # 生活成本
                city_df['rent_norm'] * 0.15 +  # 房租
                city_df['skill_score'] * 0.15 +  # 技能（已归一化）
                city_df['edu_score'] * 0.10 +  # 学历（已归一化）
                (1 - city_df['exp_score']) * 0.10  # 经验要求（已归一化，取反）
        )

        # 获取技能列
        skill_cols = [col for col in job_df.columns if
                      col.startswith('skill_') and col not in ['skill_count', 'skill_score']]

        return city_df, skill_cols, job_df

    except Exception as e:
        st.error(f"❌ 数据加载失败：{e}")
        st.code(traceback.format_exc())
        return None, None, None


# ==================== 主程序 ====================
def main():
    city_df, skill_cols, job_df = load_data()

    if city_df is None:
        st.error("❌ 数据加载失败，请检查文件")
        st.info("需要的文件：")
        st.info("1. job_data_cleaned.csv")
        st.info("2. 生活消费水平表.csv")
        return

    if len(city_df) == 0:
        st.error("❌ 没有匹配到任何城市数据！")
        return

    st.success(f"✅ 数据加载成功！共 {len(city_df)} 个城市")
    st.dataframe(city_df[['city', 'salary_avg', '每月单人预计费用/元', '租赁住宅元/㎡']])

    # ==================== 特征列 ====================
    # 使用预处理字段 + 消费数据归一化
    feature_cols = [
        'salary_score',  # 已归一化
        'livability_score',  # 综合计算
        'rent_norm',  # 归一化
        'cost_norm',  # 归一化
        'skill_score',  # 已归一化
        'edu_score',  # 已归一化
        'exp_score'  # 已归一化
    ]

    # 标准化
    scaler = StandardScaler()
    city_features = scaler.fit_transform(city_df[feature_cols].values)

    # ==================== 侧边栏 ====================
    st.sidebar.header("👤 求职者画像")

    # 学历
    education = st.sidebar.selectbox(
        "学历",
        ["博士", "硕士", "本科", "大专"],
        index=2
    )
    edu_map = {"博士": 5, "硕士": 4, "本科": 3, "大专": 2}
    edu_score = edu_map[education]
    edu_norm = edu_score / 5.0

    # 经验
    experience = st.sidebar.selectbox("工作经验", ["应届生/无经验", "1-3年", "3-5年", "5-10年", "10年以上"], index=1)
    exp_map = {"应届生/无经验": 0, "1-3年": 2, "3-5年": 4, "5-10年": 7, "10年以上": 10}
    exp_score = exp_map[experience]
    exp_norm = min(exp_score / 10.0, 1.0)

    # 技能
    available_skills = sorted([s.replace('skill_', '') for s in skill_cols])
    selected_skills = st.sidebar.multiselect("掌握技能", available_skills,
                                             default=["Python", "SQL", "Java"] if "Python" in available_skills else [])

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚖️ 权重调节")
    w_salary = st.sidebar.slider("💰 看重薪资", 1, 10, 6)
    w_livability = st.sidebar.slider("🏠 看重生活成本", 1, 10, 5)
    w_rent = st.sidebar.slider("🏚️ 看重房租", 1, 10, 4)
    w_skill = st.sidebar.slider("🔧 看重技能匹配", 1, 10, 5)

    # 薪资区间
    st.sidebar.markdown("---")
    st.sidebar.subheader("💰 期望薪资范围")

    col1, col2 = st.sidebar.columns(2)
    with col1:
        salary_min = st.number_input("最低薪资", min_value=5000, max_value=80000, value=10000, step=1000)
    with col2:
        salary_max = st.number_input("最高薪资", min_value=5000, max_value=80000, value=20000, step=1000)

    if salary_min > salary_max:
        st.sidebar.error("⚠️ 最低薪资不能大于最高薪资！")
        salary_max = salary_min + 1000

    top_k = st.sidebar.slider("推荐城市数量", 3, 10, 5)

    # ==================== 推荐逻辑 ====================
    def recommend_cities(selected_skills, salary_min, salary_max, weights, edu_norm, exp_norm, top_k=5):
        w_salary, w_livability, w_rent, w_skill = weights

        # 构建用户特征向量
        user_vector = np.zeros((1, len(feature_cols)))
        user_vector[0, 0] = w_salary / 10  # 薪资偏好
        user_vector[0, 1] = w_livability / 10  # 宜居度偏好
        user_vector[0, 2] = 1 - (w_rent / 10) * 0.6  # 房租容忍度
        user_vector[0, 3] = 1 - (w_livability / 10) * 0.5  # 生活成本容忍度
        user_vector[0, 4] = w_skill / 10  # 技能匹配
        user_vector[0, 5] = edu_norm  # 学历
        user_vector[0, 6] = 1 - exp_norm  # 经验要求（越低越好）

        user_norm = scaler.transform(user_vector)

        # 余弦相似度
        similarities = cosine_similarity(user_norm, city_features)[0]

        # 技能匹配度
        skill_match_scores = []
        for _, row in city_df.iterrows():
            if len(selected_skills) > 0:
                match_count = 0
                for skill in selected_skills:
                    skill_col = f'skill_{skill}'
                    city_data = job_df[job_df['city'] == row['city']]
                    if len(city_data) > 0 and skill_col in city_data.columns:
                        if city_data[skill_col].mean() > 0.05:
                            match_count += 1
                skill_match = match_count / max(len(selected_skills), 1)
            else:
                skill_match = 0.5
            skill_match_scores.append(skill_match)

        skill_match_scores = np.array(skill_match_scores)

        # 综合得分
        final_scores = (
                similarities * 0.40 +
                skill_match_scores * 0.30 +
                (1 - city_df['cost_income_ratio'].values / (city_df['cost_income_ratio'].max() + 0.01)) * 0.30
        )

        # 薪资区间惩罚
        salary_penalty = np.ones(len(city_df))
        for i, salary in enumerate(city_df['salary_avg'].values):
            if salary_min <= salary <= salary_max:
                salary_penalty[i] = 1.0
            elif salary < salary_min:
                gap_ratio = (salary_min - salary) / salary_min
                salary_penalty[i] = max(0.3, 1 - gap_ratio * 0.7)
            else:
                gap_ratio = (salary - salary_max) / salary_max
                salary_penalty[i] = max(0.7, 1 - gap_ratio * 0.3)

        final_scores = final_scores * salary_penalty

        city_df_copy = city_df.copy()
        city_df_copy["match_score"] = final_scores

        def get_salary_status(salary):
            if salary_min <= salary <= salary_max:
                return "✅ 符合"
            elif salary < salary_min:
                return f"⬇️ 低于期望 {salary_min - salary:.0f}元"
            else:
                return f"⬆️ 高于期望 {salary - salary_max:.0f}元"

        city_df_copy["薪资状态"] = city_df_copy["salary_avg"].apply(get_salary_status)

        return city_df_copy.sort_values("match_score", ascending=False).head(top_k)

    # ==================== 按钮 ====================
    if st.sidebar.button("🚀 开始推荐", type="primary"):
        with st.spinner("正在分析匹配中..."):
            results = recommend_cities(
                selected_skills,
                salary_min,
                salary_max,
                [w_salary, w_livability, w_rent, w_skill],
                edu_norm,
                exp_norm,
                top_k
            )

        col1, col2 = st.columns([3, 2])

        with col1:
            st.subheader(f"🏆 为您推荐的Top{top_k}城市")
            display_df = results[["city", "salary_avg", "薪资状态", "livability_score",
                                  "每月单人预计费用/元", "租赁住宅元/㎡", "match_score"]].copy()
            display_df.columns = ["城市", "平均薪资(元)", "薪资匹配", "宜居度", "月生活成本(元)", "租金(元/㎡)",
                                  "匹配得分"]
            display_df["平均薪资(元)"] = display_df["平均薪资(元)"].map(lambda x: f"¥{x:,.0f}")
            display_df["宜居度"] = display_df["宜居度"].map(lambda x: f"{x:.3f}")
            display_df["匹配得分"] = display_df["匹配得分"].map(lambda x: f"{x:.3f}")
            st.dataframe(display_df, use_container_width=True)

        with col2:
            st.subheader("📊 推荐城市对比")
            chart_data = results[["city", "livability_score", "match_score"]].melt(
                id_vars=["city"], value_vars=["livability_score", "match_score"],
                var_name="指标", value_name="得分"
            )
            st.bar_chart(chart_data.pivot(index="city", columns="指标", values="得分"))

        st.subheader("🗺️ 城市卡片速览")
        cols = st.columns(min(top_k, 5))
        for idx, (_, row) in enumerate(results.iterrows()):
            with cols[idx % len(cols)]:
                st.metric(
                    label=row["city"],
                    value=f"宜居度 {row['livability_score']:.3f}",
                    delta=f"¥{row['salary_avg']:,.0f}"
                )
                st.caption(f"🏠 租金 {row['租赁住宅元/㎡']:.1f}元/㎡")
                st.caption(f"🍜 生活成本 {row['每月单人预计费用/元']:.0f}元/月")
                st.caption(f"📊 {row['薪资状态']}")

        st.subheader("💡 匹配理由")
        for _, row in results.iterrows():
            reasons = []

            if salary_min <= row['salary_avg'] <= salary_max:
                reasons.append(f"✅ 薪资({row['salary_avg']:.0f}元)在期望区间内")
            elif row['salary_avg'] < salary_min:
                reasons.append(f"⚠️ 薪资({row['salary_avg']:.0f}元)低于期望下限")
            else:
                reasons.append(f"✅ 薪资({row['salary_avg']:.0f}元)高于期望上限")

            if row['cost_income_ratio'] < 1:
                reasons.append(f"✅ 生活成本收入比合理({row['cost_income_ratio']:.2f})")
            else:
                reasons.append(f"⚠️ 生活成本收入比偏高({row['cost_income_ratio']:.2f})")

            if row['livability_score'] > 0.5:
                reasons.append(f"✅ 宜居度较高({row['livability_score']:.3f})")

            if len(selected_skills) > 0:
                matched = []
                for skill in selected_skills:
                    skill_col = f'skill_{skill}'
                    city_data = job_df[job_df['city'] == row['city']]
                    if len(city_data) > 0 and skill_col in city_data.columns:
                        if city_data[skill_col].mean() > 0.05:
                            matched.append(skill)
                if matched:
                    reasons.append(f"✅ 技能匹配: {', '.join(matched)}")
                else:
                    reasons.append(f"⚠️ 暂无匹配的技能")

            st.info(f"**{row['city']}**：" + "；".join(reasons))

    # ==================== 数据概览 ====================
    with st.expander("📈 数据概览"):
        st.subheader("城市薪资排名")
        salary_rank = city_df.sort_values("salary_avg", ascending=False)
        st.bar_chart(salary_rank.set_index("city")["salary_avg"])

        st.subheader("城市宜居度排名")
        livability_rank = city_df.sort_values("livability_score", ascending=False)
        st.bar_chart(livability_rank.set_index("city")["livability_score"])

        st.subheader("城市完整数据")
        st.dataframe(city_df)


if __name__ == "__main__":
    main()