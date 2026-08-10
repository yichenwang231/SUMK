function [datas, mapping] = shuffle_prob(raw_data, best_view, shuffle_rate)
% rng(1,"twister");
% shuffle_data 按照比例打乱多视图数据
%
% 输入：
%   raw_data   : 1 x n_views 的 cell，每个 cell 是 d x n 的矩阵
%   best_view  : 不打乱的视图编号
%   shuffle_rate : 打乱比例 (0~1)
%
% 输出：
%   datas      : 打乱后的数据 cell
%   mapping    : 每个视图对应的行重排索引

if nargin < 3
    shuffle_rate = 1; % 默认完全打乱
end

shuffle_rate = min(max(shuffle_rate,0),1); % 限制在 0~1

n_views = length(raw_data);

% 保证行数在前
for i = 1:n_views
    raw_data{i} = raw_data{i}';  % 转成 n x d
end

datas = cell(1,n_views);
mapping = cell(1,n_views);

for a = 1:n_views
    n_view_a = size(raw_data{a},1);
    
    % 默认顺序
    mapping{a} = 1:n_view_a;
    
    if a ~= best_view
        num_shuffle = round(n_view_a * shuffle_rate);
        if num_shuffle > 0
            % 选取要打乱的索引
            shuffle_idx = randperm(n_view_a, num_shuffle);
            perm_idx = shuffle_idx(randperm(num_shuffle));
            mapping{a}(shuffle_idx) = mapping{a}(perm_idx);
        end
    end
    
    % 根据 mapping 重排
    datas{a} = raw_data{a}(mapping{a}, :);
end

% 转回 d x n
for i = 1:n_views
    datas{i} = datas{i}';
end

end
