"""Small bundled lexicons for the local person-name heuristic.

The lists are deliberately modest and offline. They only raise or lower the
confidence of a capitalised-word candidate; they never prove identity.
"""

from __future__ import annotations

GIVEN_NAMES: frozenset[str] = frozenset("""
aaron abigail adam adrian aidan alan albert alex alexander alexandra alexis alfred alice alicia alison allen
amanda amber amelia amit amy ana andre andrea andrew andy angela anil anita ann anna anne annie anthony
antonio april arjun arthur ashley audrey austin barbara barry ben benjamin beth betty beverly bill billy
bob bobby bonnie brad bradley brandon brenda brian bridget brittany bruce bryan caleb cameron carl carla
carlos carol caroline carolyn carrie catherine charles charlie charlotte chelsea cheryl chloe chris
christian christina christine christopher cindy claire clara clarence craig crystal cynthia dale daniel
danielle danny david dawn dean deborah debra denise dennis derek diana diane donald donna doris dorothy
douglas dylan earl ed eddie edward eileen elaine eleanor elena elizabeth ellen emily emma eric erica erin
ethan eugene eva evan evelyn frances francis frank fred frederick gabriel gail gary gavin george gerald
gina gloria grace greg gregory hannah harold harry heather helen henry holly howard ian irene isaac
isabella jack jackie jacob jacqueline jake james jamie jan jane janet janice jason jean jeff jeffrey
jenna jennifer jeremy jerry jesse jessica jill jim jimmy joan joanne joe joel john johnny jon jonathan
jordan jose joseph josh joshua joyce juan judith judy julia julie justin karen karl kate katherine
kathleen kathryn kathy katie kaushal kay keith kelly ken kenneth kevin kim kimberly kristen kyle larry
laura lauren lawrence leah lee leo leonard leslie lillian linda lisa liz logan lois lori louis louise
lucas lucy luis luke lynn madison maggie marc marcus margaret maria marie marilyn mark martha martin
mary matt matthew megan melanie melissa michael michelle mike miles mohammed molly monica nancy natalie
nathan neha neil nicholas nicole noah norma olivia oscar pamela patricia patrick paul paula peggy peter
phil philip phillip pooja priya rachel rahul raj ralph randy ravi raymond rebecca regina richard rick
rita rob robert robin rohan roger ronald rose roy ruby russell ruth ryan sally sam samantha samuel
sandra sanjay sara sarah scott sean sharon shawn sheila sherron shirley simon sophia stacy stanley
stephanie stephen steve steven sue sunil susan suzanne tammy tana tanya tara teresa terry theresa thomas
tiffany tim timothy tina todd tom tommy tony tracy travis troy tyler valerie vanessa victor victoria
vikram vince vincent virginia walter wanda wayne wendy william willie zachary
""".split())

# Given names that are also months: weaker evidence on their own.
AMBIGUOUS_GIVEN_NAMES: frozenset[str] = frozenset({"april", "may", "june", "august", "summer", "will", "bill", "mark", "grace", "rose", "dawn"})

SURNAMES: frozenset[str] = frozenset("""
adams allen anderson bailey baker barnes beck bell bennett brooks brown bryant butler campbell carter
chen clark coleman collins cook cooper cox cruz davis dasovich derrick diaz edwards evans fastow fisher
flores foster garcia gomez gonzalez graham gray green griffin gupta hall harris hayes henderson
hernandez hill howard hughes jackson james jenkins johnson jones kaminski kean khan kim king kitchen
kumar lavorato lay lee lewis li long lopez martin martinez mcdonald miller mitchell moore morgan morris
murphy myers nelson nguyen obrien o'brien parker patel perez perry peterson phillips powell price
ramirez reed reyes richardson rivera roberts robinson rodriguez rogers ross russell sanchez sanders
scott shah shankman sharma singh skilling smith stewart sullivan taylor thomas thompson torres turner
walker wang ward washington watson white williams wilson wood wright young zhang
""".split())

# Given names that are far more often places in this corpus (Austin, Virginia,
# Jordan, ...). Output-side single-name redaction skips them.
PLACE_LIKE_GIVEN_NAMES: frozenset[str] = frozenset({
    "austin", "virginia", "jordan", "chelsea", "georgia", "regina", "victoria", "tyler", "troy",
    "jan", "lincoln", "dean", "sterling", "houston", "dallas", "paris", "florence", "orlando",
})

HONORIFICS: frozenset[str] = frozenset({"mr", "mrs", "ms", "mx", "miss", "dr", "prof", "professor", "sir", "dame", "judge", "justice", "senator", "rep"})

# A name directly after one of these is treated as addressed to a person.
GREETINGS: frozenset[str] = frozenset({"dear", "hi", "hello", "hey", "thanks", "thank", "attn", "attention"})

# Capitalised words that start or belong to non-person phrases.
STOP_WORDS: frozenset[str] = frozenset("""
a an the this that these those our your my his her their its we i it he she they you us them
in on at for of and or but nor with by from to as if when where while after before during per via re fw fwd
cc bcc subject sent date regards best cheers please kind sincerely yours
project court case merger code board company companies inc corp corporation co llc llp ltd plc
department dept division committee council commission group team bank university college school
institute agency association foundation trust fund funds partners holdings international global
national federal state states county city town district region energy services service capital
trading gas oil power electric natural resources pipeline report reports meeting meetings agreement
contract policy policies plan plans office center centre street st avenue ave road rd lane drive
building tower plaza market markets exchange annual quarterly monthly weekly daily draft final
review summary update notice memo memorandum legal finance financial risk management data system
systems security privacy research operations sales marketing support product products customer
customers account accounts budget invoice order act law rule rules section article chapter appendix
table figure page version phase stage step task item issue question answer note notes
north south east west northern southern eastern western new old general central united american
january february march april may june july august september october november december
monday tuesday wednesday thursday friday saturday sunday today tomorrow yesterday
q1 q2 q3 q4 fy ceo cfo coo cto vp hr it ai ml usa us uk eu
""".split())
