
import streamlit as st
import pandas as pd
import requests
import plotly.express as px

# Page Setup
st.set_page_config(
    page_title="Salary Vision",
    page_icon="📊",
    layout="wide"
)

# Load Dataset
df = pd.read_excel("Salary_dataset.csv.xlsx")

# Sidebar
st.sidebar.title("📊 SALARY VISION")
st.sidebar.caption("EMPLOYEE ANALYTICS SYSTEM")

page = st.sidebar.selectbox(
    "Choose Section",
    [
        "Overview",
        "Predict Salary",
        "Salary Trends",
        "Employee Records"
    ]
)

st.sidebar.divider()
st.sidebar.info("Machine Learning: Polynomial Regression")


# OVERVIEW PAGE
if page == "Overview":

    st.title("📊 Salary Vision")
    st.subheader("Employee Salary Insights")

    st.write("Analyze employee experience and salary information.")

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Employees", len(df))

    col2.metric(
        "Average Salary",
        f"₹ {df['Salary'].mean():,.2f}"
    )

    col3.metric(
        "Highest Salary",
        f"₹ {df['Salary'].max():,.2f}"
    )

    col4.metric(
        "Average Experience",
        f"{df['YearsExperience'].mean():.2f} Years"
    )

    st.divider()

    st.subheader("Experience vs Salary")

    fig = px.scatter(
        df,
        x="YearsExperience",
        y="Salary",
        color="YearsExperience",
        size="Salary",
        color_continuous_scale="Plasma",
        title="Employee Salary Analysis"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Salary Statistics")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )


# PREDICTION PAGE
elif page == "Predict Salary":

    st.title("💰 Employee Salary Prediction")

    st.write("Enter experience to estimate the employee's salary.")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Employee Information")

        experience = st.number_input(
            "Years of Experience",
            min_value=0.0,
            max_value=50.0,
            value=5.0,
            step=0.5
        )

        predict = st.button(
            "Predict Salary",
            use_container_width=True
        )

    with right:

        st.subheader("Model Information")

        st.info(
            "Algorithm: Polynomial Regression\n\n"
            "Degree: 2\n\n"
            "Feature: YearsExperience\n\n"
            "Target: Salary"
        )

    if predict:

        input_data = {
            "experience": experience
        }

        try:

            response = requests.post(
                "http://127.0.0.1:8000/estimate-salary",
                json=input_data,
                timeout=30
            )

            response.raise_for_status()

            result = response.json()

            salary = result["predicted_salary"]

            st.divider()

            st.success("Salary Prediction Successful!")

            st.subheader("Predicted Annual Salary")

            st.title(f"₹ {salary:,.2f}")

            st.write(
                f"Experience: {experience} Years"
            )

        except requests.exceptions.RequestException as error:

            st.error(f"API Error: {error}")

        except (KeyError, ValueError):

            st.error("Unable to read prediction result.")


# SALARY TRENDS PAGE
elif page == "Salary Trends":

    st.title("📈 Salary Growth Analysis")

    st.write("Explore employee salary patterns.")

    st.divider()

    sorted_data = df.sort_values("YearsExperience")

    fig1 = px.line(
        sorted_data,
        x="YearsExperience",
        y="Salary",
        markers=True,
        title="Salary Growth Trend"
    )

    st.plotly_chart(fig1, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Experience Distribution")

        fig2 = px.histogram(
            df,
            x="YearsExperience",
            title="Experience Frequency",
            color_discrete_sequence=["#8B5CF6"]
        )

        st.plotly_chart(fig2, use_container_width=True)

    with col2:

        st.subheader("Salary Distribution")

        fig3 = px.box(
            df,
            y="Salary",
            title="Salary Range",
            color_discrete_sequence=["#EC4899"]
        )

        st.plotly_chart(fig3, use_container_width=True)


# EMPLOYEE RECORDS PAGE
elif page == "Employee Records":

    st.title("📁 Employee Records")

    st.write("View and filter employee information.")

    min_exp = float(df["YearsExperience"].min())
    max_exp = float(df["YearsExperience"].max())

    selected_exp = st.slider(
        "Select Experience Range",
        min_value=min_exp,
        max_value=max_exp,
        value=(min_exp, max_exp)
    )

    records = df[
        (df["YearsExperience"] >= selected_exp[0]) &
        (df["YearsExperience"] <= selected_exp[1])
    ]

    st.metric("Total Records", len(records))

    st.dataframe(
        records,
        use_container_width=True,
        hide_index=True
    )

    csv = records.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Employee Records",
        data=csv,
        file_name="employee_salary.csv",
        mime="text/csv"
    )
