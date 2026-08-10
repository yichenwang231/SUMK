clear;
clc;
warning('off', 'MATLAB:nearlySingularMatrix');
folder_now = pwd;
addpath([folder_now, '\funs']);
addpath([folder_now, '\dataset']);


dataname = ["MSRC-v6"];

num_runs = 5;
Zc = 1;
shuffle_rates = 1.0;
s_p_list = 4;
current_timestamp = datestr(now, 'yyyymmdd_HHMMSS');

% ===== 指标名映射 =====
metric_names = ["ACC", "NMI", "F1", "Precision", "Recall", "Purity", "ARI"];
num_metrics = length(metric_names);

% 创建一个大表文件
filename = sprintf('所有数据集实验结果汇总_%s.csv', current_timestamp);
fid = fopen(filename, 'w');

% 写大表的表头 - 包含数据集列
fprintf(fid, 'Dataset,Method,');
for j = 1:num_metrics
    fprintf(fid, '%s,', metric_names(j));
end
fprintf(fid, 'Time\n');

% 遍历所有数据集
for z = 1:length(dataname)
    fprintf('=== 处理数据集: %s ===\n', dataname(z));
    
    % 加载和预处理数据
    load(strcat('dataset/', dataname(z), '.mat'));
    X=data;Y=truelabel{1};
    c = length(unique(Y));
    n = length(Y); 
    
   
    % 数据归一化
    for v = 1:length(X)
        if size(X{v}, 2) ~= n
            X{v} = X{v}';
        end
        X{v} = normalize(X{v}, 'range');   % 特征归一化到 [0,1]
        X{v}=double(X{v});
    end
    
    num = size(X{1}, 2);

     
    for shuffle_idx = 1:length(shuffle_rates)
        shuffle_rate = shuffle_rates(shuffle_idx);
        fprintf('=== 处理 shuffle_rate = %.1f ===\n', shuffle_rate);

        effective_runs = num_runs;
        
        % 存储结果
        all_results_unaligned = zeros(effective_runs, num_metrics);
        all_results_sinkhorn = zeros(effective_runs, num_metrics);
        all_results_spar_sink = zeros(length(s_p_list), effective_runs, num_metrics);

        all_time_unaligned = zeros(effective_runs, 1);
        all_time_sinkhorn = zeros(effective_runs, 1);
        all_time_spar_sink = zeros(length(s_p_list), effective_runs);
        
        %———————————————————————————————
        %   方法运行
        %———————————————————————————————
        for run_idx = 1:effective_runs
            rng(run_idx, 'twister');
            [X_new, mapping] = shuffle_prob(X, Zc, shuffle_rate);

            ind = randsrc(num, 1, 1:c);
            inG0 = ind2vec(ind')';

         
            
           
            for sp_idx = 1:length(s_p_list)
                 sp = s_p_list(sp_idx);
                 tic;
                 [outG] = solve_sumk(X_new, inG0, sp, Zc);
                 all_time_spar_sink(sp_idx, run_idx) = toc;
                 out = vec2ind(outG');
                 ClusteringMeasure(Y, out)
                 all_results_spar_sink(sp_idx, run_idx, :) = ClusteringMeasure(Y, out);
             end
        end
        
       
               
        for sp_idx = 1:length(s_p_list)
            sp = s_p_list(sp_idx);
            fprintf(fid, '%s,Shuffle%.1f_Sparse_sp%d,', dataname(z), shuffle_rate, sp);
            cur_r = squeeze(all_results_spar_sink(sp_idx, :, :));
            cur_t = squeeze(all_time_spar_sink(sp_idx, :));
            for j = 1:num_metrics
                fprintf(fid, '%.4f±%.4f,', mean(cur_r(:, j)), std(cur_r(:, j)));
            end
            fprintf(fid, '%.4f±%.4f\n', mean(cur_t), std(cur_t));
        end
    end
    
    fprintf('数据集 %s 处理完成\n', dataname(z));
end

fclose(fid);
fprintf('所有数据集结果已保存到: %s\n', filename);
fprintf('汇总文件结构:\n');
fprintf('  - 行: 数据集 × 方法\n');
fprintf('  - 列: Dataset, Method, %s, Time\n', strjoin(metric_names, ', '));