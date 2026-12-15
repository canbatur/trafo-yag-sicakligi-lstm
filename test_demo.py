from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app.py", default_timeout=120).run()
assert not at.exception, at.exception
at.slider[0].set_value(12000).run()
assert not at.exception and len(at.metric) == 3
print("Demo testi geçti:", [m.value for m in at.metric])
