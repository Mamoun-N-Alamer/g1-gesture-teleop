"""Offline mapping and temporal tests. No SDK imports or robot connections."""
import unittest
import numpy as np

from sdk_gesture_profile import (SDK_ACTIONS, TRIGGERS, SINGLE, PAIR, Preview,
                                 candidate_for_frame)


def hand(x=.3,y=.4):
    p=np.zeros((21,2),dtype=float)
    p[:,0]=x
    p[:,1]=y
    return p


class SDKGestureTests(unittest.TestCase):
    def test_complete_mapping(self):
        ids=set(SINGLE.values())|set(PAIR.values())|{12,13,15,19,26}
        self.assertEqual(ids,set(SDK_ACTIONS))
        self.assertEqual(set(TRIGGERS),set(SDK_ACTIONS))
        self.assertEqual(len(ids),16)

    def test_all_static_triggers(self):
        for label,aid in SINGLE.items():
            self.assertEqual(candidate_for_frame([hand()],(label,.95),[(label,.95)]).action_id,aid)
        for label,aid in PAIR.items():
            self.assertEqual(candidate_for_frame([hand(),hand(.7)],(label,.95),[("no_gesture",.95)]*2).action_id,aid)
            self.assertIsNone(candidate_for_frame([hand()],(label,.95),[(label,.95)]))

    def test_left_and_right_preview_regions(self):
        for raw_x,expected in ((.8,12),(.2,13)):
            self.assertEqual(candidate_for_frame([hand(raw_x)],("mute",.95),[("mute",.95)]).action_id,expected)
        self.assertIsNone(candidate_for_frame([hand(.5)],("mute",.95),[("mute",.95)]))

    def test_ignore_classes_without_remapping(self):
        for label in ("palm","no_gesture","like","four","three","rock","little_finger"):
            self.assertIsNone(candidate_for_frame([hand()],(label,.99),[(label,.99)]))
        for label in ("timeout","take_picture","thumb_index2"):
            self.assertIsNone(candidate_for_frame([hand(.1),hand(.8)],(label,.99),[("peace",.99)]*2))
        self.assertIsNone(candidate_for_frame([hand()],("fist",.79),[("fist",.99)]))

    def test_combinations_and_hug_geometry(self):
        h=[hand(.1),hand(.8)]
        self.assertEqual(candidate_for_frame(h,("peace",.9),[("peace",.9)]*2).action_id,15)
        self.assertEqual(candidate_for_frame(h,("no_gesture",.3),[("peace",.9)]*2).action_id,15)
        self.assertEqual(candidate_for_frame(h,("palm",.9),[("palm",.9)]*2).action_id,19)
        self.assertIsNone(candidate_for_frame([hand(.4),hand(.6)],("palm",.99),[("palm",.99)]*2))
        self.assertIsNone(candidate_for_frame(h,("peace",.9),[("peace",.9),("fist",.9)]))

    def test_hold_and_reset(self):
        p=Preview()
        for t in (0.,.1,.2,.3):
            self.assertIsNone(p.update([hand()],("one",.95),[("one",.95)],t))
        self.assertEqual(p.update([hand()],("one",.95),[("one",.95)],.4).action_id,23)
        self.assertIsNone(p.update([],("no_gesture",0.),[],.5))
        self.assertIsNone(p.update([hand()],("one",.95),[("one",.95)],.6))
        self.assertIsNone(p.update([hand()],("one",.95),[("one",.95)],1.1))

    def test_wave_not_open_palm(self):
        p=Preview()
        for i in range(15):
            self.assertIsNone(p.update([hand(.5)],("palm",.95),[("palm",.95)],i*.08))
        p=Preview()
        result=[]
        for i,x in enumerate((.35,.45,.55,.45,.35,.45,.55,.45,.35)):
            c=p.update([hand(x)],("palm",.95),[("palm",.95)],i*.10)
            if c: result.append(c.action_id)
        self.assertIn(26,result)
        self.assertIsNone(p.update([hand(.5)],("four",.99),[("four",.99)],.9))
        p=Preview()
        for i,x in enumerate((.35,.45,.55,.45,.35,.45,.55,.45,.35)):
            self.assertIsNone(p.update([hand(x)],("no_gesture",.99),[("no_gesture",.99)],i*.1))

    def test_two_hands_no_accidental_single(self):
        for label in SINGLE:
            self.assertIsNone(candidate_for_frame([hand(.1),hand(.8)],(label,.99),[(label,.99),("no_gesture",.99)]))

if __name__=="__main__":
    unittest.main()
