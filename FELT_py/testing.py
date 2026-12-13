"""Small PASS/FAIL helpers shared by the test scripts."""
class Report:
    def __init__(self): self.ok = []
    def check(self, name, ok, extra=''):
        self.ok.append(bool(ok)); print(f'  {name:42s} {"PASS" if ok else "FAIL"}  {extra}')
    def done(self):
        print(f'\nOVERALL: {"PASS" if all(self.ok) else "FAIL"}'); return all(self.ok)
