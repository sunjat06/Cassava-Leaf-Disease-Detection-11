# Cassava leaf classifier
CassavaPro notebook-এর Section 9 সফল হলে একই runtime-এ ColabCell.txt-এর code একটি নতুন cell-এ চালাও। নিজের বিশ্বস্ত export ব্যবহার করো।

1. Website ZIP ও CassavaResults.zip দুটোই extract করো। সব ফাইল একই folder-এ রাখো। app.py, core.py, requirements.txt ও result-এর ১৫টি ফাইল পাশাপাশি থাকবে। বিকল্প হিসেবে ওই ১৫টি ফাইল CassavaResults নামের subfolder-এ রাখতে পারো।
2. GitHub repository-র root-এ ফাইলগুলো upload করে Commit changes দাও। মূল ZIP upload করতে হবে না। Public repository হলে model ও report সবার কাছে দৃশ্যমান থাকবে।
3. https://share.streamlit.io/ থেকে GitHub repo ও branch নির্বাচন করো। Main file app.py এবং Python 3.12 দিয়ে Deploy করো।
4. নতুন training হলে ১৫টি result file একসঙ্গে বদলাও। এই app-এ visitor-রা কেবল ছবি upload করে।
5. Local Linux test (Python 3.12) — python -m pip install -r requirements.txt তারপর python -m streamlit run app.py
