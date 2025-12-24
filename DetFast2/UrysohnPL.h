#pragma once
#include "UnivariatePL.h"
#include "Helper.h"
#include <memory>

class UrysohnPL
{
public:
	int _length;
	std::unique_ptr<std::unique_ptr<UnivariatePL>[]> _univariateList;
	UrysohnPL(std::unique_ptr<double[]>& xmin, std::unique_ptr<double[]>& xmax,
		double targetMin, double targetMax, std::unique_ptr<int[]>& layers, int len) {
		_length = len;
		double ymin = targetMin;
		double ymax = targetMax;
		//Helper::Sum2IndividualLimits(targetMin, targetMax, len, ymin, ymax);
		_univariateList = std::make_unique<std::unique_ptr<UnivariatePL>[]>(_length);
		for (int i = 0; i < _length; ++i) {
			_univariateList[i] = std::make_unique<UnivariatePL>(xmin[i], xmax[i], ymin, ymax, layers[i]);
		}
	}
	UrysohnPL(const UrysohnPL& uri) {
		_length = uri._length;
		_univariateList = std::make_unique<std::unique_ptr<UnivariatePL>[]>(_length);
		for (int i = 0; i < _length; ++i) {
			_univariateList[i] = std::make_unique<UnivariatePL>(*uri._univariateList[i]);
		}
	}
	void AddModel(const UrysohnPL& uri) {
		for (int i = 0; i < _length; ++i) {
			_univariateList[i]->AddModel(*uri._univariateList[i]);
		}
	}
	void ScaleModel(double denominator) {
		for (int i = 0; i < _length; ++i) {
			_univariateList[i]->ScaleModel(denominator);
		}
	}
	void UpdateUsingInput(double delta, std::unique_ptr<double[]>& inputs) {
		for (int i = 0; i < _length; ++i) {
			_univariateList[i]->UpdateUsingInput(inputs[i], delta);
		}
	}
	void UpdateUsingMemory(double delta) {
		for (int i = 0; i < _length; ++i) {
			_univariateList[i]->UpdateUsingMemory(delta);
		}
	}
	double GetValueUsingInput(std::unique_ptr<double[]>& inputs, bool noUpdate = false) {
		double f = 0.0;
		for (int i = 0; i < _length; ++i) {
			f += _univariateList[i]->GetFunctionUsingInput(inputs[i], noUpdate);
		}
		return f;
	}
	double GetValueUsingInput(const std::vector<double>& inputs, bool noUpdate = false) {
		double f = 0.0;
		for (int i = 0; i < _length; ++i) {
			f += _univariateList[i]->GetFunctionUsingInput(inputs[i], noUpdate);
		}
		return f;
	}
	void IncrementInner() {
		for (int i = 0; i < _length; ++i) {
			_univariateList[i]->IncrementPoints();
		}
	}
	std::unique_ptr<double[]> GetUPoints(int n) {
		return _univariateList[n]->GetAllPoints();
	}
	void ShowU() {
		for (int i = 0; i < _length; ++i) {
			_univariateList[i]->ShowFunction();
		}
	}
};

