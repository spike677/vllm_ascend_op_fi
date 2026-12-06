"""Run the fixed c19 daily checker with each item's recorded trigger input."""
import sys
from pathlib import Path

# The reviewed c19 executor directory is supplied explicitly, never cwd.
tools=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(tools))
from daily_formal_executor import DailyFormal


class SelectedDaily(DailyFormal):
    def cli(self,path,label,verb,name):
        # Preserve the same list grammar used by the existing CFE frontend.
        return super().cli(path,label,verb,'fault' if verb=='list' and not name else name)

    def run_item(self,item):
        if not isinstance(item.get('question'),str) or not item['question']:
            raise ValueError('RECORDED_TRIGGER_INPUT_REQUIRED')
        if item.get('prefix'):
            raise ValueError('TRIGGER_INPUT_ALREADY_INCLUDES_PREFIX')
        original=self.plan['questions']
        try:
            self.plan['questions']=[item['question']]
            super().run_item(item)
        finally:
            self.plan['questions']=original


if __name__=='__main__':SelectedDaily(sys.argv[2],sys.argv[3]).run()
