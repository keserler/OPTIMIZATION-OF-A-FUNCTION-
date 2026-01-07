
#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <algorithm>

using namespace std;

// Objective function: f(x,y,z,t,w) = (xyzt - (xyz)^2) / w
double f(double x, double y, double z, double t, double w) {
    return (x * y * z * t - pow(x * y * z, 2)) / w;
}

// Analytical gradient computation
vector<double> analytical_gradient(double x, double y, double z, double t, double w) {
    double xyz = x * y * z;
    double xyzt = x * y * z * t;
    
    vector<double> grad(5);
    
    // ∂f/∂x = (yzt - 2xyz²·yz) / w
    grad[0] = (y * z * t - 2 * xyz * y * z) / w;
    
    // ∂f/∂y = (xzt - 2xyz²·xz) / w
    grad[1] = (x * z * t - 2 * xyz * x * z) / w;
    
    // ∂f/∂z = (xyt - 2xyz²·xy) / w
    grad[2] = (x * y * t - 2 * xyz * x * y) / w;
    
    // ∂f/∂t = xyz / w
    grad[3] = xyz / w;
    
    // ∂f/∂w = -(xyzt - (xyz)²) / w²
    grad[4] = -(xyzt - xyz * xyz) / (w * w);
    
    return grad;
}

// Calculate vector norm
double vector_norm(const vector<double>& v) {
    double sum = 0.0;
    for (double val : v) {
        sum += val * val;
    }
    return sqrt(sum);
}

// Gradient descent with momentum
struct OptimizationResult {
    vector<double> optimal_point;
    vector<double> function_values;
    vector<double> gradient_norms;
    vector<vector<double>> points_history;
    int iterations;
};

OptimizationResult gradient_descent_momentum(
    vector<double> x0,
    double learning_rate = 0.001,
    double momentum = 0.9,
    int max_iterations = 1000,
    double tolerance = 1e-8,
    double grad_clip = 5.0
) {
    OptimizationResult result;
    vector<double> x = x0;
    vector<double> velocity(5, 0.0);
    
    result.points_history.push_back(x);
    result.function_values.push_back(f(x[0], x[1], x[2], x[3], x[4]));
    
    for (int iteration = 0; iteration < max_iterations; iteration++) {
        // Compute gradient
        vector<double> grad = analytical_gradient(x[0], x[1], x[2], x[3], x[4]);
        
        // Check for NaN or Inf
        bool has_nan = false;
        for (double g : grad) {
            if (isnan(g) || isinf(g)) {
                has_nan = true;
                break;
            }
        }
        
        if (has_nan) {
            cout << "Numerical instability at iteration " << iteration << endl;
            break;
        }
        
        // Gradient clipping
        double grad_norm = vector_norm(grad);
        if (grad_norm > grad_clip) {
            for (int i = 0; i < 5; i++) {
                grad[i] = grad[i] * (grad_clip / grad_norm);
            }
            grad_norm = grad_clip;
        }
        
        result.gradient_norms.push_back(grad_norm);
        
        // Update velocity with momentum
        for (int i = 0; i < 5; i++) {
            velocity[i] = momentum * velocity[i] - learning_rate * grad[i];
        }
        
        // Update parameters
        vector<double> x_new(5);
        for (int i = 0; i < 5; i++) {
            x_new[i] = x[i] + velocity[i];
        }
        
        // Ensure w stays positive
        if (x_new[4] <= 0) {
            x_new[4] = 0.01;
        }
        
        // Store history
        result.points_history.push_back(x_new);
        double f_new = f(x_new[0], x_new[1], x_new[2], x_new[3], x_new[4]);
        
        // Check for NaN or Inf in function value
        if (isnan(f_new) || isinf(f_new)) {
            cout << "Function value became unstable at iteration " << iteration << endl;
            break;
        }
        
        result.function_values.push_back(f_new);
        
        // Check convergence
        double diff = 0.0;
        for (int i = 0; i < 5; i++) {
            diff += pow(x_new[i] - x[i], 2);
        }
        diff = sqrt(diff);
        
        if (diff < tolerance) {
            cout << "Converged after " << iteration + 1 << " iterations" << endl;
            result.iterations = iteration + 1;
            x = x_new;
            break;
        }
        
        x = x_new;
        result.iterations = iteration + 1;
    }
    
    result.optimal_point = x;
    return result;
}

// Save results to CSV file
void save_results_to_csv(const OptimizationResult& result, const string& filename) {
    ofstream file(filename);
    
    file << "Iteration,FunctionValue,GradientNorm,x,y,z,t,w\n";
    
    for (size_t i = 0; i < result.function_values.size(); i++) {
        file << i << ","
             << result.function_values[i] << ",";
        
        if (i < result.gradient_norms.size()) {
            file << result.gradient_norms[i];
        }
        file << ",";
        
        if (i < result.points_history.size()) {
            file << result.points_history[i][0] << ","
                 << result.points_history[i][1] << ","
                 << result.points_history[i][2] << ","
                 << result.points_history[i][3] << ","
                 << result.points_history[i][4];
        }
        file << "\n";
    }
    
    file.close();
    cout << "Results saved to " << filename << endl;
}

int main() {
    // Initial point
    vector<double> x0 = {0.5,0.5, 0.5, 1.0 , 2.0};// BURADA BÜTÜN 5 DEĞERİN NASIL DEĞERLENDİRİLDİĞİNE DAHA NET BİR DEĞERLEME YAPMAK GEREKİYOR
    
   
    cout << "GRADIENT DESCENT WITH MOMENTUM OPTIMIZATION" << endl;
   cout << endl ;
    cout << "\nObjective function: f(x,y,z,t,w) = (xyzt - (xyz)²) / w" << endl;
    cout << "Initial point: x0 = [" << x0[0] << ", " << x0[1] << ", " 
         << x0[2] << ", " << x0[3] << ", " << x0[4] << "]" << endl;
    cout << fixed << setprecision(6);
    cout << "Initial function value: f(x0) = " << f(x0[0], x0[1], x0[2], x0[3], x0[4]) << endl;
    
    // Run optimization
    cout << "\n" << string(60, '-') << endl;
    cout << "Running optimization with momentum β=0.9..." << endl;
    cout << string(60, '-') << endl;
    
    OptimizationResult result = gradient_descent_momentum(
        x0,
        0.001,  // learning_rate
        0.9,    // momentum
        1000,   // max_iterations
        1e-8,   // tolerance
        5.0     // grad_clip
    );
    
    cout << "\nOptimal point found:" << endl;
    cout << "  x = " << result.optimal_point[0] << endl;
    cout << "  y = " << result.optimal_point[1] << endl;
    cout << "  z = " << result.optimal_point[2] << endl;
    cout << "  t = " << result.optimal_point[3] << endl;
    cout << "  w = " << result.optimal_point[4] << endl;
    cout << "\nOptimal function value: f(x*) = " 
         << f(result.optimal_point[0], result.optimal_point[1], 
              result.optimal_point[2], result.optimal_point[3], 
              result.optimal_point[4]) << endl;
    cout << "Total iterations: " << result.iterations << endl;
    
    if (!result.gradient_norms.empty()) {
        cout << scientific << setprecision(2);
        cout << "Final gradient norm: " << result.gradient_norms.back() << endl;
    }
    
 cout << endl ;
    
   
    cout << "OPTIMIZATION COMPLETE" << endl;
   
    
    return 0;
}
