%% FAMILIARISATION VERSION
% Approximately 15 seconds
%
% Sequence:
%   Ready screen (1.5 s)
%   Initial fixation/waiting period (3 s)
%   Random stimulus (500 ms)
%   Interstimulus interval (1-3 s, jittered)
%   Repeat until ~15 s have elapsed
%
% No responses are collected and no data are saved.

rng('shuffle');
clear;
clc;
close all;

%% -------------------- SETTINGS --------------------

screenNum = 0;              % Change if necessary
totalDuration = 15;         % Total familiarisation duration (seconds)

readyDuration = 1.5;        % "Ready..." duration
initialWait = 3;            % Waiting time before first stimulus

stimDuration = 0.5;         % Stimulus duration = 500 ms

isiFixed = 1;               % Fixed component of ISI (seconds)
isiJitter = 2;              % Random jitter: 0-2 seconds
                            % Therefore ISI = 1-3 seconds

backgroundColor = [80 80 80];
fixationColor = [230 230 230];
fixationSize = 15;

%% -------------------- PSYCHTOOLBOX SETUP --------------------

Screen('Preference', 'Verbosity', 0);
Screen('Preference', 'SkipSyncTests', 1);
Screen('Preference', 'VisualDebugLevel', 0);

KbName('UnifyKeyNames');
HideCursor;

try

    % Open screen
    [wPtr, rect] = Screen('OpenWindow', screenNum, backgroundColor);

    % Screen information
    monitorFlipInterval = Screen('GetFlipInterval', wPtr);
    [X, Y] = RectCenter(rect);

    %% -------------------- READY SCREEN --------------------

    Screen('FillRect', wPtr, backgroundColor);

    Screen('TextSize', wPtr, 50);
    % DrawFormattedText(wPtr, 'Ready...', 'center', 'center', [0 0 0]);
    Screen('DrawText', wPtr, 'Ready...', X-110, Y-45, [0 0 0]);

    Screen('Flip', wPtr);

    WaitSecs(readyDuration);


    %% -------------------- INITIAL WAITING PERIOD --------------------

    % Display fixation point
    Screen('DrawDots', wPtr, [X; Y], fixationSize, ...
        fixationColor, [0 0], 1);

    Screen('Flip', wPtr);

    WaitSecs(initialWait);


    %% -------------------- LOAD STIMULI --------------------

    stimulusFiles = {
        'S_S.png'
        'S_H.png'
        'H_S.png'
        'H_H.png'
    };


    %% -------------------- START FAMILIARISATION --------------------

    experimentStart = GetSecs;

    while (GetSecs - experimentStart) < totalDuration

        %% Randomly select one of the four stimuli

        stimulusNumber = randi(4);

        img = imread(stimulusFiles{stimulusNumber});

        % Resize stimulus
        img = imresize(img, 0.8);

        % Create Psychtoolbox texture
        tex = Screen('MakeTexture', wPtr, img);


        %% -------------------- SHOW STIMULUS --------------------

        Screen('DrawTexture', wPtr, tex);

        % Stimulus onset
        stimOnset = Screen('Flip', wPtr);


        % Keep stimulus visible for exactly 500 ms
        Screen('DrawTexture', wPtr, tex);
        Screen('Flip', wPtr, stimOnset + stimDuration);


        %% -------------------- REMOVE STIMULUS --------------------

        % Display fixation point
        Screen('DrawDots', wPtr, [X; Y], fixationSize, ...
            fixationColor, [0 0], 1);

        Screen('Flip', wPtr);


        %% -------------------- INTERSTIMULUS INTERVAL --------------------

        % Fixed component + random jitter
        %
        % ISI = 1 + random value between 0 and 2
        % Therefore ISI is between 1 and 3 seconds.

        isi = isiFixed + isiJitter * rand;

        WaitSecs(isi);


        %% -------------------- CLOSE TEXTURE --------------------

        Screen('Close', tex);

    end


    %% -------------------- END --------------------

    % Leave fixation/background on screen briefly
    Screen('FillRect', wPtr, backgroundColor);
    Screen('Flip', wPtr);

    WaitSecs(0.5);


    %% -------------------- CLOSE --------------------

    ShowCursor;
    Screen('CloseAll');


catch ME

    % Make sure the screen is restored if something goes wrong
    ShowCursor;
    Screen('CloseAll');

    rethrow(ME);

end
