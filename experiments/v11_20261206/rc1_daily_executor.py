"""Daily full-logits collection for c22/c23 comparison, never an L3 grant."""
import sys
from pathlib import Path
if __name__=='__main__':sys.path.insert(0,str(Path(sys.argv[1])/'tools-r3'))
from server_executor import Executor
from rc1_profile_executor import AcceptanceMixed


class DailyMixed(AcceptanceMixed):
    def run_item(self,item):
        if self.mode!='daily':raise ValueError('DAILY_COMPARISON_MODE_REQUIRED')
        self.profile=item['profile']
        if self.profile not in ('text','vision','b8','8k','communication'):raise ValueError('UNREVIEWED_PROFILE')
        original=self.plan['questions'];self.plan['questions']=list(item['questions'])
        if len(self.plan['questions'])!=8:raise ValueError('FULL_EIGHT_QUESTION_SUITE_REQUIRED')
        try:return Executor.run_item(self,item)
        finally:self.plan['questions']=original


if __name__=='__main__':DailyMixed(sys.argv[1],sys.argv[2]).run()
