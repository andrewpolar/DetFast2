//Concept: Andrew Polar and Mike Poluektov
//Developer Andrew Polar

// License
// If the end user somehow manages to make billions of US dollars using this code,
// and happens to meet the developer begging for change outside a McDonald's,
// they are under no obligation to buy the developer a sandwich.

// Symmetry Clause
// Likewise, if the developer becomes rich and famous by publishing this code,
// and meets an unfortunate end user who went bankrupt using it,
// the developer is also under no obligation to buy the end user a sandwich.

//Publications:
//https://www.sciencedirect.com/science/article/abs/pii/S0016003220301149
//https://www.sciencedirect.com/science/article/abs/pii/S0952197620303742
//https://link.springer.com/article/10.1007/s10994-025-06800-6

//Website:
//http://OpenKAN.org

//This is concurrent training test on disjoints.

#include <iostream>
#include <random>
#include <thread>
#include <vector>
#include <chrono>
#include "KANAddendPL.h"
#include "Helper.h"

double validation(const std::vector<std::unique_ptr<KANAddendPL>>& addends,
    const std::vector<std::vector<double>>& features, const std::vector<double>& targets,
    int nRecords) {

    auto model_validation = std::vector<double>(nRecords);
    for (int i = 0; i < nRecords; ++i) {
        double vmodel = 0.0;
        for (size_t j = 0; j < addends.size(); ++j) {
            vmodel += addends[j]->ComputeUsingInput(features[i], true);
        }
        model_validation[i] = vmodel;
    }
    return Helper::Pearson(model_validation, targets, nRecords);
}

void training(std::vector<std::unique_ptr<KANAddendPL>>& addends,
    const std::vector<std::vector<double>>& features, const std::vector<double>& targets,
    int start, int end, int nRecords, double mu) {

    int nAddends = (int)addends.size();
    for (int idx = start; idx < end; ++idx) {
        int record = idx;
        if (record >= nRecords) record -= nRecords;

        double model = 0.0;
        for (int j = 0; j < nAddends; ++j) {
            model += addends[j]->ComputeUsingInput(features[record], false);
        }
        
        double residual = (targets[record] - model) * mu;
        for (int j = 0; j < nAddends; ++j) {
            addends[j]->UpdateUsingMemory(residual);
        }
    }
}

void Training() {

    //This is for 4 by 4 matrices
    //Dataset
    const int nTrainingRecords = 100'000;
    const int nValidationRecords = 20'000;
    const int nMatrixSize = 4;
    const double min = 0.0;
    const double max = 10.0;
    const int nFeatures = nMatrixSize * nMatrixSize;

    //Hyperparameters
    const int nAddends = 70;  //must be divisible by number of threads
    const double mu = 0.1;
    const int nInnerPoints = 3;
    const int nOuterPoints = 30;
    const double termination = 0.97;

    //Parameters for threading
    const int nBatchSize = 50'000;
    const int nLoops = 16;
    const int nBatches = 2;

    //Initialization of data
    auto inputs_training = Helper::GenerateInput2(nTrainingRecords, nFeatures, min, max);
    auto inputs_validation = Helper::GenerateInput2(nValidationRecords, nFeatures, min, max);
    auto targets_training = Helper::ComputeDeterminantTarget(inputs_training, nMatrixSize, nTrainingRecords);
    auto targets_validation = Helper::ComputeDeterminantTarget(inputs_validation, nMatrixSize, nValidationRecords);

    printf("Dataset is generated\n");

    auto tstart = std::chrono::high_resolution_clock::now();

    double targetMin = *std::min_element(targets_training.begin(), targets_training.end());
    double targetMax = *std::max_element(targets_training.begin(), targets_training.end());

    auto xmin = std::make_unique<double[]>(nFeatures);
    auto xmax = std::make_unique<double[]>(nFeatures);
    for (size_t i = 0; i < nFeatures; ++i) {
        xmin[i] = min;
        xmax[i] = max;
    }

    //Initialize objects
    std::vector<std::unique_ptr<KANAddendPL>> addends;
    for (int i = 0; i < nAddends; ++i) {
        addends.push_back(std::make_unique<KANAddendPL>(xmin, xmax, targetMin, targetMax, nInnerPoints, nOuterPoints, nFeatures, nAddends));
    }

    //first concurrent stage is pretraining, random pairs are trained individually, it is only good for very approximate model
    printf("Pretraining started ...\n");
    auto pairs = Helper::MakePairs(nAddends);

    //pairs of addends
    std::vector<std::thread> pre_threads;
    for (auto& p : pairs) {
        int first = p.first;
        int second = p.second;
        pre_threads.emplace_back([first, second, &inputs_training, &targets_training, mu, nTrainingRecords, &addends]() {
            for (int epoch = 0; epoch < 2; ++epoch) {
                for (int i = 0; i < nTrainingRecords; ++i) {
                    double model = addends[first]->ComputeUsingInput(inputs_training[i]);
                    model += addends[second]->ComputeUsingInput(inputs_training[i]);
                    double residual = targets_training[i] - model;
                    residual *= mu;
                    addends[first]->UpdateUsingMemory(residual);
                    addends[second]->UpdateUsingMemory(residual);
                }
            }
            });
    }
    for (auto& t : pre_threads) {
        t.join();
    }
    auto tend_pre = std::chrono::high_resolution_clock::now();
    auto ms_pre = std::chrono::duration_cast<std::chrono::milliseconds>(tend_pre - tstart);
    double pearson_pre = validation(addends, inputs_validation, targets_validation, nValidationRecords);
    printf("Pretraining ended, Pearson %f, time %2.1f\n", pearson_pre, static_cast<double>(ms_pre.count()));

    std::vector<std::vector<std::unique_ptr<KANAddendPL>>> copies;
    copies.resize(nBatches);

    for (int b = 0; b < nBatches; ++b) {
        copies[b].clear();
        for (int i = 0; i < nAddends; ++i) {
            copies[b].push_back(std::make_unique<KANAddendPL>(*addends[i]));
        }
    }

    //Training
    int start = 0;
    std::vector<std::thread> threads;
    for (int loop = 0; loop < nLoops; ++loop) {
        threads.clear();

        for (int b = 0; b < nBatches; ++b) {

            int threadStart = start;
            int threadEnd = start + nBatchSize;

            threads.emplace_back(
                training,
                std::ref(copies[b]),
                std::ref(inputs_training),
                std::cref(targets_training),
                threadStart,
                threadEnd,
                nTrainingRecords,
                mu
            );

            start += nBatchSize;
            if (start >= nTrainingRecords) start -= nTrainingRecords;
        }

        for (auto& t : threads) {
            t.join();
        }

        auto tend = std::chrono::high_resolution_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(tend - tstart);

        //validation
        printf("Loop %d", loop);
        printf(" Pearsons: ");
        bool allGood = true;
        for (int b = 0; b < nBatches; ++b) {
            double p = validation(copies[b], inputs_validation, targets_validation, nValidationRecords);
            printf(" %6.3f", p);
            if (p <= termination) allGood = false;
        }
        printf(", time in ms %7.1f\n", static_cast<double>(ms.count()));
        if (allGood) break;

        // average all models into copies[0]
        for (int b = 1; b < nBatches; ++b) {
            for (int i = 0; i < nAddends; ++i) {
                copies[0][i]->AddModel(*copies[b][i]);
            }
        }

        // scale by number of batches
        for (int i = 0; i < nAddends; ++i) {
            copies[0][i]->ScaleModel(static_cast<double>(nBatches));
        }

        // replicate averaged model back to all copies
        for (int b = 1; b < nBatches; ++b) {
            copies[b].clear();
            for (int i = 0; i < nAddends; ++i) {
                copies[b].push_back(std::make_unique<KANAddendPL>(*copies[0][i]));
            }
        }
    }
}

int main() {
    printf("Processing started ...\n");
    Training();
}


