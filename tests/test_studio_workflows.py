import sys
import csv
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sipy_next import workflows as w
from sipy_next.data import mean_spectrum
ROOT=Path(__file__).resolve().parents[1]


class ScientificWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=mean_spectrum(w.load_measurements(ROOT/'examples'/'20240829_col32_1mMNaCl.csv'))

    def test_import_matches_reference(self):
        self.assertEqual(len(w.load_measurements(ROOT/'examples'/'20240828_col32_1mMNaCl.csv')),3)
        self.assertAlmostEqual(abs(self.s.impedance_ohm[np.argmin(abs(self.s.frequency_hz-1))]),76708.517,delta=2)

    def test_custom_multiple_channels(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'20240101_test.csv'
            with p.open('w',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['Frequency[Hz]','Phase_Shift[rad]','Impedance[Ohms]','Phase_Shift[rad].1','Impedance[Ohms].1'])
                for f in (1,10,100,1000):writer.writerow([f,-.1,1000,-.2,2000])
            spectra=w.load_measurements(p,custom=True)
            self.assertEqual(len(spectra),2);self.assertAlmostEqual(abs(spectra[1].impedance_ohm[0]),2000)

    def test_calibration(self):
        x=np.array([.1,.2,.4]);z=100/(2.85*x)
        self.assertAlmostEqual(w.calibrate(x,z)['k_cm'],2.85,places=10)

    def test_original_family_equations(self):
        f=np.geomspace(.01,1e4,50);p=np.array([np.log(.01),.2,np.log(.3),.7])
        q=(2j*np.pi*f*.3)**.7
        expected=.01*(1+.2/.8*(1-1/(1+q)))
        self.assertTrue(np.allclose(w.conductivity_model(f,p,'Standard'),expected))
        hw=np.array([np.log(.01),.1,np.log(2),.2]);d=1+2*(2j*np.pi*f)**.2
        expected=.01/(1+3*.1/2-9*.1/(2+3*.1)*(1-1/d))
        self.assertTrue(np.allclose(w.conductivity_model(f,hw,'Halverson–Wait'),expected))

    def test_remote_component_sum(self):
        for family in ('RQ','Pelton','HN'):
            result=w.remote_fit(self.s,family,1,False,False)
            self.assertTrue(np.allclose(result['prediction'],result['baseline']+np.sum(result['components'],axis=0)))

    def test_conductivity_families_recover_synthetic_curves(self):
        for family in ('Standard','Generalized','Pelton conductivity','Cole–Davidson','Halverson–Wait'):
            p=[np.log(.01),.2,np.log(.01),.6]
            if family=='Generalized':p.append(.8)
            if family=='Halverson–Wait':p=[np.log(.01),.1,0,.2]
            y=w.conductivity_model(self.s.frequency_hz,p,family)
            synthetic=replace(self.s,impedance_ohm=100/(2.85*y))
            result=w.conductivity_fit(synthetic,2.85,family)
            self.assertLess(np.max(abs(result['fitted_points']-y))/np.max(abs(y)),.005,family)

    def test_debye_positive_distribution(self):
        f=self.s.frequency_hz;y=.01+.003*(2j*np.pi*f*.01)/(1+2j*np.pi*f*.01)
        r=w.debye(replace(self.s,impedance_ohm=100/(2.85*y)),2.85,60,.001)
        self.assertTrue(np.all(r['strength']>=0));self.assertLess(r['rmse']/.01,.02)
        self.assertTrue(0<r['chargeability']<1)

    def test_imaginary_identifiability(self):
        f=self.s.frequency_hz;y=.01+.003*(2j*np.pi*f*.01)**.7/(1+(2j*np.pi*f*.01)**.7)
        r=w.imaginary_fit(replace(self.s,impedance_ohm=100/(2.85*y)),2.85,1)
        self.assertAlmostEqual(r['parameters'][0]['tau_s'],.01,places=5)

    def test_trends(self):
        x=np.arange(1,10,dtype=float);grid,y=w.trend(x,2*x+3,'Linear')
        self.assertTrue(np.allclose(y,2*grid+3))
        for kind in ('Polynomial','Logarithmic','Power law','Exponential','Savitzky–Golay'):
            gx,gy=w.trend(x,2*x+3,kind);self.assertTrue(np.all(np.isfinite(gy)))

if __name__=='__main__':unittest.main()
