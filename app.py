import json

import streamlit as st

from main_pipeline import analyze_issue_url, run_pipeline

st.title("Анализ GitHub Issues")

mode = st.radio("Что анализируем", ["Ссылка на issue", "Свой текст и репозиторий"])
if mode == "Ссылка на issue":
    issue_url = st.text_input("Ссылка", placeholder="https://github.com/owner/repo/issues/123")
else:
    source = st.text_input("Репозиторий (ссылка или папка)", value="demo_shop")
    text = st.text_area("Описание проблемы")

ref = st.text_input("Ветка / тег / коммит (необязательно)") or None

if st.button("Анализировать"):
    try:
        with st.status("Работаю...", expanded=True) as status:
            if mode == "Ссылка на issue":
                report = analyze_issue_url(issue_url, ref, log=st.write)
            else:
                issue = {"title": text, "body": ""}
                report = run_pipeline(issue, source, ref, log=st.write)
            status.update(label="Готово", state="complete", expanded=False)
        st.session_state["report"] = report
    except Exception as error:
        st.error(f"Ошибка: {error}")

report = st.session_state.get("report")
if report:
    if report["confirmed"]:
        st.success("Critic подтвердил найденное место")
    else:
        st.warning("Critic НЕ подтвердил найденное место, проверьте вручную")
    st.markdown(report["markdown"])

    with st.expander("Ход проверки (Retriever и Critic)"):
        st.json(report["rounds"])
    st.download_button("Скачать JSON", json.dumps(report, ensure_ascii=False, indent=2),
                       file_name="report.json")